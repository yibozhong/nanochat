from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.nested_feature_bounds import INITIAL_RADIUS, refine
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_nested_depth_state_against_independent_endpoint_cuts(gpu):
    center = torch.randn(3, 11, device='cuda', dtype=torch.float64, requires_grad=True)
    writes = torch.randn(16, *center.shape, device='cuda', dtype=center.dtype, requires_grad=True)
    radius = torch.full_like(center, INITIAL_RADIUS)
    m, r = center, radius
    lo, hi = center - radius, center + radius
    distance = torch.zeros_like(m)
    for update in writes.unbind():
        old_m = m
        m, r = refine(m, r, update)
        fraction = (update / INITIAL_RADIUS).tanh()
        old_lo, old_hi = lo, hi
        lo = old_lo + (old_hi-old_lo)*fraction.clamp_min(0)
        hi = old_hi + (old_hi-old_lo)*fraction.clamp_max(0)
        assert (lo >= old_lo).all() and (hi <= old_hi).all()
        torch.testing.assert_close(m, (hi+lo)*.5)
        torch.testing.assert_close(r, (hi-lo)*.5)
        distance = distance + (m-old_m).abs()
        torch.testing.assert_close(r+distance, radius)
    wm, wr = torch.randn_like(m), torch.randn_like(r)
    actual = torch.autograd.grad((m*wm+r*wr).sum(), (center,writes))
    expected = torch.autograd.grad((((hi+lo)*wm+(hi-lo)*wr)*.5).sum(), (center,writes))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


def test_opposing_writes_use_the_same_radius_and_zero_write_has_unit_derivative(gpu):
    m = torch.zeros(2, device='cuda', dtype=torch.float32)
    r = torch.full_like(m, INITIAL_RADIUS)
    u = torch.zeros_like(m, requires_grad=True)
    new_m, new_r = refine(m, r, u)
    torch.testing.assert_close(new_m, m)
    torch.testing.assert_close(new_r, r)
    torch.testing.assert_close(torch.autograd.grad(new_m.sum(), u)[0], torch.ones_like(u))
    # First cut discards the bottom half. The opposite cut discards half of what remains.
    half = torch.full_like(m, .5).atanh()*INITIAL_RADIUS
    m1, r1 = refine(m, r, half)
    m2, r2 = refine(m1, r1, -half)
    torch.testing.assert_close(m2-r2, m)
    torch.testing.assert_close(m2+r2, m+2)


def test_model_with_causal_cache_and_gradients(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, nested_feature_bounds=True), perturb=False)
    ids, labels = inputs()
    assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters()))
    assert all(torch.equal(p, vanilla.get_parameter(n)) for n, p in model.named_parameters())
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    with torch.no_grad():
        assert torch.equal(model(ids), vanilla(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.025)
            b.mlp.c_proj.weight.normal_(std=.025)
        vanilla.load_state_dict(model.state_dict())
        logits = model(ids)
        assert not torch.equal(logits, vanilla(ids))
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 3) % cfg.vocab_size
        assert torch.equal(logits[:, :8], model(changed)[:, :8])
        cache = KVCache(2, cfg.heads, 32, 64, cfg.depth, 'cuda', torch.bfloat16)
        parts = [model(ids[:, a:b].contiguous(), kv_cache=cache) for a,b in [(0,5),(5,6),(6,16)]]
        assert (torch.cat(parts, 1)-logits).norm() < .025*logits.norm()
        cache.reset()
        assert cache.get_pos()==0
    loss = model(ids, labels)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.wte.weight.grad.abs().sum()>0
    assert model_cost(model.config)['estimated_training_flops'] > model_cost(cfg)['estimated_training_flops']
