from dataclasses import replace

import pytest
import torch

from nanochat.future_read_interference import advance
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_explicit_future_reads_and_derivatives(gpu):
    def sample(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.float64, requires_grad=True)

    width = 12
    common, attn, mlp = [sample(2, 3, width) for _ in range(3)]
    bank = sample(2, 3, 3, width)
    current, future, controls = sample(2, 3, 3).tanh(), sample(2, 3, 5, 3).tanh(), sample(4, width+1)
    state = torch.einsum('btk,btkd->btd', current, bank) + common
    prior = torch.einsum('btsk,btkd->btsd', future, bank) + common.unsqueeze(-2)
    x = state * (state.square().mean(-1, keepdim=True)+1e-5).rsqrt()
    instr = (torch.einsum('btd,kd->btk',x,controls[..., :-1])+controls[..., -1]).tanh()
    p = 1. + .3 * torch.einsum('btsk,btk->bts', future, instr[..., :3])
    w = (p / p.sum(-1, keepdim=True)).unsqueeze(-1)
    incoming = attn + mlp
    posted = state + (1.+instr[..., 3:])*incoming
    provisional = prior + incoming.unsqueeze(-2)
    gap = posted - (w * provisional).sum(-2)
    optimal = (w / w.square().sum(-2, keepdim=True)) * gap.unsqueeze(-2)
    torch.testing.assert_close((w*(provisional+optimal)).sum(-2), posted)

    # Any perturbation in the null space keeps the weighted mean fixed.
    noise = torch.randn_like(provisional)
    noise -= (w / w.square().sum(-2, keepdim=True)) * (w*noise).sum(-2, keepdim=True)
    torch.testing.assert_close((optimal*noise).sum((-1,-2)), torch.zeros_like(p[..., 0]))
    assert (optimal.square().sum((-1,-2)) <= (optimal+noise).square().sum((-1,-2))).all()

    for mode in ('projected', 'uniform', 'local'):
        got, base, *vectors = advance((state,common,*bank.unbind(-2)), attn,mlp,current,future,controls,mode)
        if mode == 'projected':
            expected = provisional + optimal
        elif mode == 'uniform':
            expected = provisional + gap.unsqueeze(-2)
        else:
            expected = provisional + (w/w.square().sum(-2,keepdim=True)) * (instr[..., 3:]*incoming).unsqueeze(-2)
        actual = base.unsqueeze(-2) + torch.einsum('btsk,btkd->btsd',future,torch.stack(vectors,dim=-2))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(got, expected[..., 0, :])
        probe = torch.randn_like(actual)
        inputs=(common,bank,attn,mlp,current,future,controls)
        for a,b in zip(torch.autograd.grad((actual*probe).sum(),inputs,retain_graph=True),
                       torch.autograd.grad((expected*probe).sum(),inputs,retain_graph=True)):
            torch.testing.assert_close(a,b)


def test_backbone_and_decoder(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=80,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,future_read_interference=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,future_read_interference=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    controls={id(b.prospective_controls) for b in model.blocks} | {id(model.prospective_addresses)}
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
        assert set(missing)==({'prospective_addresses'} | {f'blocks.{i}.prospective_controls' for i in range(cfg.depth)}) and not unexpected
        for b in model.blocks:
            b.prospective_controls.normal_(std=.25)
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
        for mode in ('plain','uniform','local'):
            for b in model.blocks:
                b.prospective_mode=mode
            got=model(ids)
            assert not torch.equal(full,got)
            if mode=='plain':
                assert torch.equal(got,vanilla(ids))
        for b in model.blocks:
            b.prospective_mode='projected'
    loss=model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.prospective_controls.grad.norm()>0 for b in model.blocks)
    assert model.prospective_addresses.grad.norm()>0


def test_fused_forecast_state_and_derivative(gpu):
    def sample(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device='cuda', dtype=dtype, requires_grad=True)

    state = tuple(sample(7, 12, 48) for _ in range(5))
    attn, mlp = sample(7, 12, 48), sample(7, 12, 48)
    current, future = sample(7,12,3,dtype=torch.float32).tanh(), sample(7,12,5,3,dtype=torch.float32).tanh()
    controls = .07*sample(4,49,dtype=torch.float32)
    args = (state, attn, mlp, current, future, controls, 'projected')
    actual, expected = advance(*args, fused=True), advance(*args)
    probes = [torch.randn_like(v) for v in actual]
    for out, ref in zip(actual, expected):
        torch.testing.assert_close(out, ref, rtol=.008, atol=.008)
    inputs = (*state, attn, mlp, current, future, controls)
    for out, ref in zip(torch.autograd.grad(actual, inputs, probes, retain_graph=True),
                        torch.autograd.grad(expected, inputs, probes)):
        assert (out.float()-ref.float()).norm() < .007*ref.float().norm()
