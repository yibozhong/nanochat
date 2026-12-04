"""Single-GPU, checkpoint-frozen comparison of embedding perturbations with real MuonAdamW updates."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nanochat import optim
from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for, schedule
from nanochat.data_optimization import GradientAlignment, LookaheadDataOptimization, PROBE_RADIUS
from nanochat.packed_training import PackedData, json_write, seed_all


def dot(a, b):
    return torch.stack([(value.float()*b[name].float()).sum() for name, value in a.items()]).sum()


def adam_next_and_reference(p, g, future, first, second, lr, wd, b1, b2, eps, step):
    """Return the rounded next weight and negative update VJP before final storage rounding."""
    g = g.float()
    m = torch.lerp(first.float(), g, 1-b1)
    v = torch.lerp(second.float(), g.square(), 1-b2)
    correction = 1-b2**step
    rms = (v/correction).sqrt()
    denom = rms+eps
    rate = lr/(1-b1**step)
    new_p = (p.float()*(1-lr*wd) - rate*(m/denom)).to(p.dtype)
    # At unused coordinates m=v=g=0, g/denom has a finite derivative.
    drms = torch.where(rms > 0, ((1-b2)/correction)*g/torch.where(rms>0, rms, 1.), 0.)
    sensitivity = rate * ((1-b1) - (m/denom)*drms) / denom
    return new_p, future.float()*sensitivity


def muon_next(g, p, first, second, momentum, beta2, lr, wd, ns_steps, red_dim):
    # Reuse the optimizer's Nesterov, row equilibration, Polar Express and
    # variance normalization. Only private copies of the moments may be written.
    direction = optim.muon_direction(g.clone(), first.clone(), second.clone(),
                                     momentum, beta2, ns_steps, red_dim, p.dtype)
    return p - (lr*direction + lr*wd*p*((direction*p) >= 0))


compiled_adam = torch.compile(adam_next_and_reference, dynamic=False, fullgraph=True)
compiled_muon = torch.compile(muon_next, dynamic=False, fullgraph=True)


def check_smooth_vjps():
    """Check sign and jacobian orientation on smooth FD controls before testing rounded updates."""
    gen = torch.Generator(device='cuda').manual_seed(105)
    def rand(*shape):
        return torch.randn(shape, device='cuda', generator=gen)
    p, g, future, m = (rand(3, 24, 16) for _ in range(4))
    v = rand(3,24,1).square()+.5
    scalar = lambda x: torch.tensor(x,device='cuda')
    result = {}
    with patch.object(optim, 'COMPUTE_DTYPE', torch.float32):
        for kind in ('adamw','muon'):
            if kind == 'adamw':
                def transform(x):
                    return adam_next_and_reference(p, x, future, m, v, .003, .01, .8, .96, 1e-8, 40)[0]
                _, descent = adam_next_and_reference(p,g,future,m,v,.003,.01,.8,.96,1e-8,40)
            else:
                # Zero decay here keeps this smooth reference off the sign-mask discontinuities.
                def transform(x):
                    return muon_next(x,p,m,v,scalar(.9),scalar(.95),scalar(.005),scalar(0.),5,-1)
                leaf = g.detach().requires_grad_()
                descent = -torch.autograd.grad(transform(leaf),leaf,grad_outputs=future)[0]
            unit = descent/descent.norm()
            h = .001*g.norm()
            fd = ((transform(g+h*unit)-transform(g-h*unit))*future).sum()/(2*h)
            expected = -(descent*unit).sum()
            error = ((fd-expected).abs()/expected.abs()).item()
            if not error < .025:
                raise ValueError(f'{kind} smooth directional derivative mismatch {error}')
            result[kind] = error
    return result


def optimizer_reference(model, opt, clean, future, ids, audit):
    names = {id(p):n for n,p in model.named_parameters()}
    ref, predicted, checks = {}, {}, []
    for group in opt.param_groups:
        ps = group['params']
        keys = [names[id(p)] for p in ps]
        state = opt.state[ps[0]]
        lr, wd = group['lr'], group['weight_decay']
        if group['kind'] == 'adamw':
            b1,b2 = group['betas']
            for p,name in zip(ps,keys,strict=True):
                st=opt.state[p]
                fixed=(st['exp_avg'], st['exp_avg_sq'], lr, wd, b1, b2, group['eps'], st['step']+1)
                updated, ref[name] = compiled_adam(p.detach(), clean[name], future[name], *fixed)
                if audit: predicted[name] = updated
        else:
            assert group['kind']=='muon'
            p = torch.stack([p.detach() for p in ps])
            g = torch.stack([clean[n] for n in keys]).requires_grad_()
            f = torch.stack([future[n] for n in keys])
            cast=lambda x: torch.tensor(x,dtype=torch.float32)
            effective_lr = lr*max(1.,p.size(-2)/p.size(-1))**.5
            fixed=(state['momentum_buffer'],state['second_momentum_buffer'],cast(group['momentum']),
                   cast(group['beta2']),cast(effective_lr),cast(wd),group['ns_steps'],-1 if p.size(-2)>=p.size(-1) else -2)
            updated = compiled_muon(g,p,*fixed)
            descent = -torch.autograd.grad(updated,g,grad_outputs=f)[0].detach()
            ref.update(zip(keys,descent.unbind(),strict=True))
            if audit:
                predicted.update(zip(keys,updated.detach().unbind(),strict=True))
                # Directional secant of the actual-precision functional forward.
                # The sign mask and BF16 rounding make its small-scale slope piecewise.
                with torch.no_grad():
                    unit = descent/descent.norm()
                    h = .01*g.norm()
                    fd = (((compiled_muon(g+h*unit,p,*fixed) - compiled_muon(g-h*unit,p,*fixed))*f).sum()/(2*h))
                    checks.append(dict(shape=list(p.shape),secant_to_vjp=float(fd/(-descent.norm()))))
    # An absent current input row has identically zero mixed derivative. Drop
    # precisely those rows before choosing the single global FD scale. Record
    # how much of the full adjoint the embedding gather would discard.
    emb = ref['wte.weight']
    active = torch.zeros(emb.shape[0], device=emb.device, dtype=torch.bool)
    active[ids.flatten()] = True
    total = dot(ref,ref)
    original = emb.square().sum()
    ref['wte.weight'] = emb * active[:, None]
    dropped = (original - ref['wte.weight'].square().sum()) / total
    return ref, predicted, dict(inactive_embedding_squared_fraction=dropped.item(), muon_secants=checks)


def metrics(trial, ref, next_batch, dev, before):
    displacement = {n: p.detach().float()-before[n].detach().float() for n,p in trial.named_parameters()}
    projection = dot(displacement,ref).item()
    norm = dot(displacement,displacement).sqrt().item()
    with torch.no_grad():
        future_ce=trial(*next_batch).item()
        dev_ce=sum(trial(x,y).item() for x,y in dev)/len(dev)
    return dict(projected_change=projection, update_norm=norm,
                descent_cosine=-projection/(norm*dot(ref,ref).sqrt().item()),
                next_clean_ce=future_ce, dev_ce=dev_ce)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    out=Path(args.output)
    seed_all(42);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    configure_attention('fa2')
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    assert state['run_id']=='2a32100d' and state['step']==5000
    config=ConnectionConfig.from_checkpoint(state['config'])
    model=ConnectionModel(config).prepare(compile_blocks=True)
    trial=ConnectionModel(config).prepare(compile_blocks=True)
    model.load_state_dict(state['model'])
    opt, decay = optimizer_for(model); trial_opt,_=optimizer_for(trial)
    opt.load_state_dict(state['optimizer'])
    step=state['step']; schedule(opt,step,state['protocol']['schedule_steps'],decay)
    saved_opt=opt.state_dict()
    del state
    before=dict(model.named_parameters())
    data=PackedData('../data')
    dev=[data.batch('dev',i,16) for i in range(0,len(data.arrays['dev']),16)]
    align=GradientAlignment(.1)
    smooth=check_smooth_vjps()
    print('SMOOTH_VJP',smooth,flush=True)
    with torch.no_grad(): initial_dev=sum(model(x,y).item() for x,y in dev)/len(dev)
    assert abs(initial_dev-3.82846576)<2e-5, initial_dev
    result=dict(source_run='2a32100d',checkpoint_step=step,seed=42,initial_dev_ce=initial_dev,
                gpu=torch.cuda.get_device_name(),strength=.1,parameter_probe_radius=PROBE_RADIUS,
                smooth_vjp_relative_errors=smooth, pairs=[])
    for i in range(32):
        index=step+1+2*i  # skip the batch already used as reference by the checkpoint
        current=data.batch('train',16*index,16); following=data.batch('train',16*(index+1),16)
        future=LookaheadDataOptimization.reference_gradient(model,following,16)
        clean=LookaheadDataOptimization.reference_gradient(model,current,16)
        aware, predicted, audit=optimizer_reference(model,opt,clean,future,current[0],i==0)
        emb=model.wte(current[0]).detach()
        entry=dict(pair=i+1,current_zero_based_batch=index,next_zero_based_batch=index+1,audit=audit,arms={})
        with torch.no_grad(): entry['next_before']=model(*following).item()
        for arm,reference in [('clean',None),('raw',future),('aware',aware)]:
            trial.load_state_dict(model.state_dict())
            trial_opt.load_state_dict(copy.deepcopy(saved_opt));trial_opt.zero_grad(set_to_none=True)
            if reference is None:
                for name,param in trial.named_parameters(): param.grad=clean[name]
            else:
                delta=align.perturbation(model,*current,emb,align.probes(model,reference))
                actual=trial.wte(current[0])
                loss=trial(*current,input_embeddings=(actual+delta).to(actual.dtype))
                loss.backward()
                if i==0:
                    ratio=(delta.norm(dim=(-2,-1))/emb.float().norm(dim=(-2,-1))).tolist()
                    if not all(abs(v-.1)<1e-4 for v in ratio):raise ValueError(f'{arm} input norm: {ratio}')
                    entry['audit'][arm+'_relative_norm_range']=[min(ratio),max(ratio)]
                    half=align.perturbation(model,*current,emb,align.probes(model,reference,radius=PROBE_RADIUS/2))
                    entry['audit'][arm+'_half_radius_cosine']=torch.nn.functional.cosine_similarity(delta.flatten(1),half.flatten(1)).mean().item()
            trial_opt.step()
            entry['arms'][arm]=metrics(trial,future,following,dev,before)
            if i==0 and arm=='clean':
                # Validate the forward map underlying the adjoint against the real
                # optimizer, separately for input embeddings, head and backbone.
                real={n:q.detach().float()-before[n].detach().float() for n,q in trial.named_parameters()}
                for label,keys in [('input',['wte.weight']),('head',['lm_head.weight']),('blocks',[n for n in real if n.startswith('blocks.')])]:
                    error={n:real[n]-(predicted[n].float()-before[n].detach().float()) for n in keys}
                    want={n:real[n] for n in keys}
                    relative=(dot(error,error)/dot(want,want)).sqrt().item()
                    entry['audit'][label+'_forward_relative_error']=relative
                    if not relative<.1:raise ValueError(f'{label} functional/real update discrepancy: {relative}')
        if not all(math.isfinite(v) for arm in entry['arms'].values() for v in arm.values()):
            raise FloatingPointError('Nonfinite paired metric')
        result['pairs'].append(entry);json_write(out,result)
        print('PAIR',i+1,json.dumps(entry['arms']),flush=True)
    result['summary']={}
    for base in ('clean','raw'):
        stats={}
        for key in ('projected_change','next_clean_ce','dev_ce','descent_cosine','update_norm'):
            diffs=[r['arms']['aware'][key]-r['arms'][base][key] for r in result['pairs']]
            stats[key]=dict(mean=statistics.mean(diffs),median=statistics.median(diffs),lower=sum(x<0 for x in diffs),higher=sum(x>0 for x in diffs))
        result['summary']['aware_minus_'+base]=stats
    json_write(out,result);print('COMPLETE',json.dumps(result['summary']),flush=True)


if __name__=='__main__':
    main()
