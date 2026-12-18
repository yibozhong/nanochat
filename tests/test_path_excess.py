from dataclasses import asdict, replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make
from nanochat.path_excess import path_integral, path_ffn, corrected_features


def test_segment_value_and_gradient(gpu):
    a = torch.tensor([0., 2., -2., -1., 1., 0., 3., 1.], device='cuda', requires_grad=True)
    b = torch.tensor([0., 2., -2., 1., -1., 3., 0., 4.], device='cuda', requires_grad=True)
    i = path_integral(a, b)
    torch.testing.assert_close(i, a.new_tensor([0., 4., 0., 1/6, 1/6, 3., 3., 7.]))
    da, db = torch.autograd.grad(i.sum(), (a, b))
    torch.testing.assert_close(da, a.new_tensor([0., 2., 0., 1/12, 5/12, 1., 2., 2.]))
    torch.testing.assert_close(db, b.new_tensor([0., 2., 0., 5/12, 1/12, 2., 1., 3.]))


def test_ffn_against_dense_quadrature(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero', path_excess=True)
    mlp = make(cfg, perturb=False).blocks[0].mlp
    with torch.no_grad():
        mlp.c_proj.weight.normal_(std=.02)
        q0, q1 = torch.randn((2, 2, 4, 128), device='cuda', dtype=torch.bfloat16)
        a, b = mlp.c_fc(q0).float(), mlp.c_fc(q1).float()
        t = (torch.arange(512, device='cuda')[:, None, None, None] + .5) / 512
        mean = torch.lerp(a, b, t).relu().square().mean(0)
        torch.testing.assert_close(path_integral(a, b), mean, rtol=2e-5, atol=1e-5)
        endpoint = b.relu().square()
        corrected = endpoint + (mean - ((a+b)*.5).relu().square())
        expected = mlp.c_proj(corrected.to(q0.dtype))
        assert (path_ffn(mlp, q0, q1) - expected).norm() < .01 * expected.norm()


def test_excess_keeps_endpoint_direction_and_flat_path_gradient(gpu):
    a = torch.tensor([-1., 1., 2., -2., 0., 1.], device='cuda', requires_grad=True)
    b = torch.tensor([1., -1., 2., -2., 0., 4.], device='cuda', requires_grad=True)
    v = corrected_features(a, b)
    torch.testing.assert_close(v, a.new_tensor([1+1/6, 1/6, 4., 0., 0., 16.75]))
    assert (v >= b.relu().square()).all()
    da, db = torch.autograd.grad(v[2:5].sum(), (a, b))
    torch.testing.assert_close(da, torch.zeros_like(a))
    torch.testing.assert_close(db, b.new_tensor([0., 0., 4., 0., 0., 0.]))


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, path_excess=True), perturb=False)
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
