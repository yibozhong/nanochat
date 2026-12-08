"""Check signed evidence, gradients and causal inference on the production GPU backend."""
from dataclasses import replace

import torch
from nanochat.connection_model import ConnectionConfig, cancellation_read, optimizer_for
from nanochat.connection_cost import model_cost
from nanochat.engine import KVCache
from nanochat.gpt import norm
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_cancellation_identity_and_gradient(gpu):
    writes = torch.randn(17, 2, 32, device='cuda', requires_grad=True)
    gain = torch.randn(32, device='cuda', requires_grad=True)
    net = writes.sum(0)
    result = cancellation_read(net, writes.abs().sum(0), gain)
    positive = writes.clamp_min(0).sum(0)
    negative = (-writes).clamp_min(0).sum(0)
    expected = positive - negative + gain * torch.minimum(positive, negative)
    torch.testing.assert_close(result, expected)
    grad = torch.autograd.grad(result.sum(), (writes, gain))
    oracle = torch.autograd.grad(expected.sum(), (writes, gain))
    for actual, reference in zip(grad, oracle):
        torch.testing.assert_close(actual, reference)


def test_cancelled_writes_in_backbone(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    plain = make(cfg, perturb=True)
    seed_all(42)
    model = make(replace(cfg, residual_cancellation=True), perturb=True)
    ids, targets = inputs()
    gains = [p for name, p in model.named_parameters() if name.endswith('cancellation_gain')]
    assert sum(p.numel() for p in gains) == model_cost(model.config)['additional_parameters'] == 2*cfg.depth*cfg.width
    with torch.no_grad():
        for name, ref in plain.named_parameters():
            assert torch.equal(model.get_parameter(name), ref)
        assert all(p.count_nonzero() == 0 for p in gains)
        assert torch.equal(plain(ids), model(ids))
        for gain in gains:
            gain.fill_(0.5)
        h = norm(model.wte(ids))
        magnitude = h.abs()
        cos, sin = model.cos[:, :ids.size(1)], model.sin[:, :ids.size(1)]
        def read():
            cancelled = (magnitude.float() - h.float().abs()).clamp_min(0) * 0.5
            return (h.float() + 0.5 * cancelled).to(h.dtype)
        for block in model.blocks:
            attn = block.attention_branch(read(), cos, sin)
            h, magnitude = h + attn, magnitude + attn.abs()
            mlp = block.mlp_branch(read())
            h, magnitude = h + mlp, magnitude + mlp.abs()
        assert torch.equal(norm(read()), model.hidden(ids))
        logits = model(ids)
        assert not torch.equal(logits, plain(ids))
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(logits[:, :8], model(changed)[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        chunks = torch.cat([model(part.contiguous(), kv_cache=cache) for part in ids.split(8, dim=1)], dim=1)
        assert cache.get_pos() == ids.size(1) and (logits-chunks).norm() < .025*logits.norm()
    model(ids, targets).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in gains)
    opt, _ = optimizer_for(model)
    members = {id(p) for g in opt.param_groups if g['kind']=='adamw' and g['weight_decay']==0 for p in g['params']}
    assert members == {id(p) for p in gains}
