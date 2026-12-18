from dataclasses import asdict, replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make
from nanochat.uniform_flow import schedule, write


@pytest.mark.parametrize('depth', [1, 3, 8])
def test_uniform_release_and_gradient(gpu, depth):
    n = 2*depth
    updates = torch.randn(n, 2, 32, device='cuda', requires_grad=True)
    start = torch.randn_like(updates[0], requires_grad=True)
    h, u = start, torch.zeros_like(start)
    weights = schedule(depth).cuda()
    assert weights.shape == (depth, 2)
    for i, step in enumerate(weights.flatten()):
        h, u = write(h, u, updates[i], step)
        exact = start.double() + sum(updates[j].double() * ((i+1-j)/(n-j)) for j in range(i+1))
        torch.testing.assert_close(h.double(), exact, rtol=1.e-5, atol=5.e-6)
    torch.testing.assert_close(h, start + updates.sum(0), rtol=1.e-5, atol=5.e-6)
    dh, df = torch.autograd.grad(h.sum(), (start, updates))
    torch.testing.assert_close(dh, torch.ones_like(start))
    torch.testing.assert_close(df, torch.ones_like(updates))


def test_constant_speed_without_new_writes(gpu):
    h = torch.zeros((2, 64), device='cuda', dtype=torch.bfloat16)
    u = torch.zeros_like(h)
    for i, step in enumerate(schedule(8).cuda().flatten()):
        f = torch.ones_like(h) if i == 0 else torch.zeros_like(h)
        h, u = write(h, u, f, step)
        assert h.dtype == u.dtype == f.dtype
        assert (h == (i+1)/16).all() and (u == 1/16).all()


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, uniform_flow=True), perturb=False)
    assert ConnectionConfig.from_checkpoint(asdict(model.config)) == model.config
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in vanilla.parameters())
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in vanilla.named_parameters():
            assert torch.equal(value, model.get_parameter(name))
        assert torch.equal(model(ids), vanilla(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        vanilla.load_state_dict(model.state_dict())
        assert not torch.equal(full, vanilla(ids))
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 11) % cfg.vocab_size
        assert torch.equal(model(changed)[:, :8], full[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([model(ids[:, lo:hi].contiguous(), kv_cache=cache)
                             for lo, hi in ((0, 7), (7, 8), (8, 16))], dim=1)
        assert cache.get_pos() == ids.size(1) and (decoded-full).norm() < .025 * full.norm()
    loss = model(ids, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
