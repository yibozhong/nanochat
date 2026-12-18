from dataclasses import asdict, replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make
from nanochat.direction_split import schedule, write


@pytest.mark.parametrize('R', [1, 3, 16])
def test_projection_and_gradient(gpu, R):
    h, r, f = [torch.randn(4, 3, 8, device='cuda') for _ in range(3)]
    r[0] = 0
    f[0] = 0
    f[1] = -r[1]
    f[2] = -.25 * r[2]
    args = tuple(t.requires_grad_() for t in (h, r, f))
    result = torch.stack(write(*args, schedule(8).cuda().flatten()[-R]))
    x, y, z = [t.double() for t in args]
    gap = y + z
    c = (gap*z).sum(-1, keepdim=True) / (
        gap.square().sum(-1, keepdim=True) + z.square().sum(-1, keepdim=True) + z.size(-1)*.05**2)
    w = c * gap
    target = torch.stack((x + z - w + (y+w)/R, (R-1)*(y+w)/R))
    torch.testing.assert_close(result.double(), target, atol=2e-6, rtol=1e-5)
    probe = torch.randn_like(result)
    measured = torch.autograd.grad((probe*result).sum(), args)
    oracle = torch.autograd.grad((probe*target).sum(), args)
    for grad, ref in zip(measured, oracle):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=2e-5)


def test_total_and_constant_release(gpu):
    h = torch.randn(3, 128, device='cuda')
    r = torch.zeros_like(h)
    total = h.double()
    for i, keep in enumerate(schedule(8).cuda().flatten()):
        f = torch.randn_like(h) if i < 8 else torch.zeros_like(h)
        before = h
        total = total + f.double()
        h, r = write(h, r, f, keep)
        torch.testing.assert_close((h+r).double(), total, atol=8e-6, rtol=1e-5)
        if i == 7:
            rate = r/8
        if i >= 8:
            torch.testing.assert_close(h-before, rate, atol=2e-6, rtol=1e-5)
    assert not r.count_nonzero()


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, direction_split=True), perturb=False)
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
