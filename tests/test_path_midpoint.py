from dataclasses import asdict, replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make
from nanochat.path_midpoint import path_ffn


def test_midpoint_before_nonlinearity_and_gradient(gpu):
    q0 = torch.tensor([-1., 2., 1., 0.], device='cuda', requires_grad=True)
    q1 = torch.tensor([1., 2., 3., -2.], device='cuda', requires_grad=True)
    out = path_ffn(lambda q: q.relu().square(), q0, q1)
    torch.testing.assert_close(out, q0.new_tensor([0., 4., 4., 0.]))
    da, db = torch.autograd.grad(out.sum(), (q0, q1))
    torch.testing.assert_close(da, q0.new_tensor([0., 2., 2., 0.]))
    torch.testing.assert_close(da, db)


def test_read_midpoint_once(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero', path_midpoint=True)
    mlp = make(cfg, perturb=False).blocks[0].mlp
    with torch.no_grad():
        mlp.c_proj.weight.normal_(std=.02)
        a, b = torch.randn((2, 3, 8, 128), device='cuda', dtype=torch.bfloat16)
        reads = []
        hook = mlp.c_fc.register_forward_pre_hook(lambda _, args: reads.append(args[0]))
        y = path_ffn(mlp, a, b)
        hook.remove()
        x, = reads
        assert torch.equal(x, torch.lerp(a.float(), b.float(), .5).to(a.dtype))
        assert torch.equal(y, path_ffn(mlp, b, a))
        assert torch.equal(mlp(a), path_ffn(mlp, a, a))
        assert not torch.equal(y, mlp(b))


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, path_midpoint=True), perturb=False)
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
