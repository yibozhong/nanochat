from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.ffn_depth_attention import FFNDepthAttention
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make  # noqa: F401


def test_explicit_projected_attention_outputs_and_gradients(gpu):
    layer = FFNDepthAttention(24, 3).cuda()
    sources = tuple(torch.randn(2, 5, 24, device='cuda', requires_grad=True) for _ in range(4))
    got, weights = layer(sources)

    # Independent reference: project every K and V before mixing, as in ordinary attention.
    bank = torch.stack(sources, dim=2)
    q = layer.c_q(sources[-1]).reshape(2, 5, 3, 8)
    k = layer.c_k(bank).reshape(2, 5, 4, 3, 8)
    v = layer.c_v(bank).reshape_as(k)
    eps = torch.finfo(q.dtype).eps
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps) * 1.2
    k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps) * 1.2
    p = (torch.einsum('bthd,btlhd->bthl', q, k) / 8**0.5).softmax(-1)
    expected = layer.c_proj(torch.einsum('bthl,btlhd->bthd', p, v).flatten(-2))
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(weights, p.mean(dim=2))
    grad = torch.randn_like(got)
    variables = (*sources, *layer.parameters())
    for actual, reference in zip(torch.autograd.grad(got, variables, grad),
                                 torch.autograd.grad(expected, variables, grad), strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-4)
        assert torch.isfinite(actual).all() and actual.norm() > 0


def test_vanilla_initialization_optimizer_causality_and_cache(gpu):
    cfg = ConnectionConfig(depth=3, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    seed_all(42)
    baseline = make(cfg, perturb=False)
    seed_all(42)
    trial = make(replace(cfg, ffn_depth_mix=True, ffn_depth_mix_projected=True), perturb=False)
    for name, param in baseline.named_parameters():
        assert torch.equal(param, trial.get_parameter(name))
    assert sum(p.numel() for p in trial.parameters()) - sum(p.numel() for p in baseline.parameters()) == 4*cfg.ffn_width**2
    opt, _ = optimizer_for(trial)
    muon = {id(p) for group in opt.param_groups if group['kind']=='muon' for p in group['params']}
    assert all(id(p) in muon for p in trial.blocks[-1].depth_attention.parameters())
    x, y = inputs()
    with torch.no_grad():
        assert torch.equal(trial(x), baseline(x))
        for block in trial.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        trial.ffn_layer_sums = torch.zeros(cfg.depth, device='cuda')
        logits = trial(x)
        weights = trial.ffn_layer_sums / x.numel()
        assert (weights > 0).all() and abs(weights.sum().item()-1.) < 1e-5
        trial.ffn_layer_sums = None
        changed = x.clone()
        changed[:, 8:] = (x[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(trial(changed)[:, :8], logits[:, :8])
        cache = KVCache(x.size(0), cfg.heads, cfg.sequence_length, cfg.width//cfg.heads,
                        cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([trial(x[:, i:i+1].contiguous(), kv_cache=cache) for i in range(x.size(1))], dim=1)
        assert cache.get_pos() == x.size(1) and (decoded-logits).norm() < .025*logits.norm()
    trial(x, y, dense=True).backward()
    for p in trial.blocks[-1].depth_attention.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
