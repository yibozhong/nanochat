"""GPU checks for lexical conditioning, plane rotations and cache behavior."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for, rotation_coefficients, rotated_write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_rotation_math(gpu):
    u = torch.linspace(-2, 2, 32, device='cuda').requires_grad_()
    c, s = rotation_coefficients(u)
    torch.testing.assert_close(c, (2*u.atan()).cos())
    torch.testing.assert_close(s, (2*u.atan()).sin())
    update = torch.randn(7, 64, device='cuda')
    result = rotated_write(torch.zeros_like(update), update, (c,s))
    torch.testing.assert_close(result.norm(dim=-1), update.norm(dim=-1))
    a, b = result.chunk(2, dim=-1)
    z = torch.complex(*update.chunk(2, dim=-1)) * torch.exp(2j*u.atan())
    torch.testing.assert_close(torch.complex(a,b), z)
    g = torch.autograd.grad(result.sum(), u)[0]
    ref = torch.autograd.grad((z.real+z.imag).sum(), u)[0]
    torch.testing.assert_close(g, ref, rtol=2e-5, atol=3e-5)


def test_conditioning_gradients_and_cache(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    plain = make(cfg, perturb=True)
    seed_all(42)
    model = make(replace(cfg, lexical_residual_rotation=True), perturb=True)
    ids, targets = inputs()
    with torch.no_grad():
        for name, ref in plain.named_parameters():
            assert torch.equal(model.get_parameter(name), ref)
        table = model.rotation_table.weight
        estimate = model_cost(model.config)
        assert estimate['additional_parameters'] == table.numel()
        assert estimate['estimated_training_flops'] > model_cost(cfg)['estimated_training_flops']
        assert table.count_nonzero() == 0
        assert torch.equal(model(ids), plain(ids))
        table.normal_(std=.35)
        full = model(ids)
        assert not torch.equal(full, plain(ids))
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:] + 1) % cfg.vocab_size
        assert torch.equal(full[:,:8], model(changed)[:,:8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        chunks = torch.cat([model(part.contiguous(), kv_cache=cache) for part in ids.split(8, dim=1)], dim=1)
        assert cache.get_pos() == ids.size(1) and (full-chunks).norm() < .025*full.norm()
    opt, _ = optimizer_for(model)
    assert any(any(p is table for p in group['params']) and any(p is model.wte.weight for p in group['params'])
               and group['kind']=='adamw' for group in opt.param_groups)
    model(ids,targets).backward()
    grad = table.grad.float()
    assert torch.isfinite(grad).all() and grad.norm()>0
    seen = torch.zeros(cfg.vocab_size, device='cuda', dtype=torch.bool)
    seen[ids.flatten()] = True
    assert grad[~seen].count_nonzero() == 0
