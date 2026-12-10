import math
from dataclasses import replace

import pytest
import torch

from nanochat.ellipsoidal_depth_read import initial_state, write
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_explicit_history_and_gradient(gpu):
    entries = torch.randn(6, 2, 3, 12, device='cuda', dtype=torch.float64, requires_grad=True)
    controls = torch.randn(5, 6, 2, 3, device='cuda', dtype=torch.float64, requires_grad=True)
    for mode in ('joint', 'per_source', 'matched', 'lexical', 'plain'):
        state = initial_state(entries[0], mode)
        for i in range(5):
            radius = math.sqrt(i+1)
            state = write(state, entries[i+1], controls[i], radius, mode)
            history = entries[:i+2].unflatten(-1, (6, 2))
            mean = history.sum(0)
            x = mean*(mean.square().mean((-2,-1),keepdim=True)+1e-5).rsqrt()
            w = controls[i]
            vector_q = torch.einsum('btgj,gkj->btgk',x,w[..., :2])+w[..., 2]
            dots = (history*vector_q).sum(-1, keepdim=True)
            shared = radius*dots/(1+dots.square().sum(0)).sqrt()
            joint = (shared*history).sum(0)
            assert (shared.square().sum(0) <= radius**2+1e-12).all()
            if mode in ('per_source', 'matched'):
                individual = (radius*dots/(1+dots.square()).sqrt()*history).sum(0)
                if mode == 'matched':
                    individual = individual*(joint.norm(dim=-1, keepdim=True)/individual.norm(dim=-1, keepdim=True).clamp_min(1e-20))
                shift = individual
            elif mode=='lexical':
                shift = radius*dots[0]*(1+dots[0].square()).rsqrt()*history[0]
            else:
                shift = joint if mode=='joint' else torch.zeros_like(mean)
            expected=(mean+shift).flatten(-2)
            torch.testing.assert_close(state[0], expected)
            if mode=='joint':
                assert state[-1]==()
        if mode=='joint':
            probe = torch.randn_like(expected)
            def grads(y):
                return torch.autograd.grad((y*probe).sum(), (entries, controls), retain_graph=True)
            for got, ref in zip(grads(state[0]),grads(expected)):
                torch.testing.assert_close(got, ref)


def test_backbone_and_decoder(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=80,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,ellipsoidal_depth_read=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,ellipsoidal_depth_read=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    for block in model.blocks:
        block.fuse_ellipsoid_joint = True
    controls={id(b.ellipsoid_controls) for b in model.blocks}
    opt,_=optimizer_for(model)
    group=next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids=torch.randint(0,256,(2,41),device='cuda')
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected=model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.ellipsoid_controls' for i in range(cfg.depth)} and not unexpected
        for b in model.blocks:
            b.ellipsoid_controls.normal_(std=.25)
        full=model(ids)
        alt=ids.clone()
        alt[:,10:]=(alt[:,10:]+7)%256
        assert torch.equal(full[:,:10],model(alt)[:,:10])
        def cache(b):
            return KVCache(b,2,80,64,3,'cuda',torch.bfloat16)
        kv=cache(2)
        chunks=[model(ids[:,a:b].contiguous(),kv_cache=kv) for a,b in [(0,1),(1,7),(7,41)]]
        assert kv.get_pos()==41 and (torch.cat(chunks,1)-full).norm()<.025*full.norm()
        first=cache(1)
        model(ids[:1,:11].contiguous(),kv_cache=first)
        kv.reset();kv.prefill(first)
        suffix=model(ids[:,11:].contiguous(),kv_cache=kv)
        joint=model(torch.cat((ids[:1,:11].expand(2,-1),ids[:,11:]),1))[:,11:]
        assert (suffix-joint).norm()<.025*joint.norm()
        for mode in ('plain','per_source','matched','lexical'):
            for b in model.blocks:
                b.ellipsoid_mode=mode
            got=model(ids)
            assert not torch.equal(full,got)
            if mode=='plain':
                assert torch.equal(got,vanilla(ids))
        for b in model.blocks:
            b.ellipsoid_mode='joint'
    loss=model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.ellipsoid_controls.grad.norm()>0 for b in model.blocks)


def test_fused_pair_write(gpu):
    rows, width = 19, 64
    mean, update = [torch.randn(rows, width, device='cuda', dtype=torch.bfloat16,
                                requires_grad=True) for _ in range(2)]
    moment = initial_state(torch.randn_like(mean), 'joint')[2].detach().requires_grad_()
    controls = (.2 * torch.randn(width//2, 2, 3, device='cuda')).requires_grad_()
    radius = torch.tensor(2., device='cuda')
    inputs = (mean, update, moment, controls)
    state = (mean, mean, moment, ())
    ref = write(state, update, controls, 2., 'joint')[:3]
    actual = write(state, update, controls, radius, 'joint', fused=True)[:3]
    upstream = [torch.randn_like(x) for x in actual]
    for x, y in zip(actual, ref):
        torch.testing.assert_close(x, y, rtol=.008, atol=.008)
    grads = torch.autograd.grad(actual, inputs, upstream)
    expected = torch.autograd.grad(ref, inputs, upstream)
    for grad, other in zip(grads, expected):
        assert (grad.float()-other.float()).norm() < .006 * other.float().norm()
