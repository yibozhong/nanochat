from dataclasses import replace

import pytest
import torch

from nanochat.conservative_residual import cyclic_indices, exchange, initial_state
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


@pytest.mark.parametrize('shift', [0, 1, 4])
def test_odds_transfer_and_gradients(gpu, shift):
    h = torch.randn(4, 16, device='cuda', requires_grad=True)
    total = (h.detach().abs() + .1 + torch.rand_like(h)).requires_grad_()
    force = torch.randn_like(h, requires_grad=True)
    indices = cyclic_indices(16,shift,device=h.device) if shift else None
    measured = torch.stack(exchange((h,total),force,indices))
    # Explicitly enumerate nonnegative edge masses, then renormalize tilted odds.
    x, t, f = h.double(), total.double(), force.double()
    plus, minus = (t+x)/2, (t-x)/2
    index = (torch.arange(16,device='cuda')+shift)%16
    rival = minus[:,index]
    log_odds = (plus/rival).log() + 2*(.95*f.tanh()).atanh()
    new_plus = (plus+rival)*log_odds.sigmoid()
    new_minus = (plus+rival-new_plus)[:,torch.argsort(index)]
    reference = torch.stack((new_plus-new_minus,new_plus+new_minus))
    torch.testing.assert_close(measured.double(),reference,rtol=2e-5,atol=1e-6)
    weight = torch.randn_like(measured)
    variables = (h,total,force)
    for got,want in zip(torch.autograd.grad((measured*weight).sum(),variables),
                        torch.autograd.grad((reference*weight).sum(),variables)):
        torch.testing.assert_close(got,want,rtol=2e-5,atol=2e-6)
    no_force = exchange((h,total),torch.zeros_like(force),indices)
    assert torch.equal(no_force[0],h) and torch.equal(no_force[1],total)


def test_mass_after_machine_precision_writes(gpu):
    h=torch.randn(256,512,device='cuda',dtype=torch.bfloat16)
    state=initial_state(h)
    total=state[1].float().sum(-1)
    for i in range(8):
        for shift in (0,1<<i):
            indices=cyclic_indices(512,shift,device=h.device) if shift else None
            state=exchange(state,3*torch.randn_like(h),indices)
            assert torch.isfinite(state[0]).all() and torch.isfinite(state[1]).all()
            assert (state[1]>=state[0].abs()).all()
    torch.testing.assert_close(state[1].float().sum(-1),total,rtol=.003,atol=.02)


@pytest.mark.parametrize('fp32', [False, True])
def test_model_cache_causality_and_original_parameters(gpu, fp32):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                         streams=1,residual_projection_init='zero')
    base=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,conservative_residual=True,conservative_fp32=fp32),perturb=False)
    ids,gold=inputs()
    assert dict(base.named_parameters()).keys()==dict(model.named_parameters()).keys()
    assert all(torch.equal(p,model.get_parameter(name)) for name,p in base.named_parameters())
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    with torch.no_grad():
        assert torch.equal(model(ids),base(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        full=model(ids)
        modified=ids.clone()
        modified[:,8:]=(modified[:,8:]+17)%cfg.vocab_size
        assert torch.equal(model(modified)[:,:8],full[:,:8])
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        decoded=torch.cat([model(ids[:,start:end].contiguous(),kv_cache=cache)
                           for start,end in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==16 and (decoded-full).norm()<.025*full.norm()
    model(ids,gold).backward()
    for b in model.blocks:
        for p in (b.attn.c_proj.weight,b.mlp.c_proj.weight):
            assert torch.isfinite(p.grad).all() and p.grad.norm()>0


def test_mass_margin_near_equal_state(gpu):
    h = torch.tensor([1 - 2**-13], device='cuda')
    t = torch.ones_like(h)
    force = torch.ones_like(h, dtype=torch.bfloat16, requires_grad=True)
    got, total = exchange((h, t), force)
    assert h.item() < got.item() < total.item()
    assert torch.autograd.grad(got.sum(), force)[0].item() > 0
    legacy, legacy_total = exchange((h.bfloat16(), t.bfloat16()), force)
    assert torch.equal(legacy, legacy_total)


def test_precision_resume_identity():
    from scripts.connection_train import check_resume_protocol
    parent = dict(commit='old', run_id='same', recipe='vanilla_conservative_residual', steps=30518, seed=42)
    source = dict(parent, commit='new', mass_state_dtype='float32',
                  mass_precision_repair=dict(previous_commit='old', step=50))
    protocol = dict(steps=30518, seed=42)
    ckpt = dict(source=parent, run_id='same', step=50, protocol=protocol)
    assert check_resume_protocol(ckpt, source, protocol, latest=True)
    assert check_resume_protocol(dict(ckpt, step=0), source, protocol, latest=False)
    for bad in (dict(ckpt, step=49), dict(ckpt, source=dict(parent, seed=0)),
                dict(ckpt, protocol=dict(protocol, steps=50)), dict(ckpt, run_id='other')):
        with pytest.raises(AssertionError):
            check_resume_protocol(bad, source, protocol, latest=True)
