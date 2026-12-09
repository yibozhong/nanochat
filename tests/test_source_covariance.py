from dataclasses import asdict, replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.gpt import shift_value_product
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_same_marginals_different_binding(gpu):
    pairs = torch.tensor([[[1, 1, 0, 0], [-1, -1, 0, 0]],
                          [[1, -1, 0, 0], [-1, 1, 0, 0]]], device='cuda', dtype=torch.float64)
    torch.testing.assert_close(pairs.mean(dim=1), torch.zeros_like(pairs[:, 0]))
    result = shift_value_product(shift_value_product(pairs).mean(1), subtract=True)
    torch.testing.assert_close(result[:, 2], pairs.new_tensor([1., -1.]))
    torch.testing.assert_close(shift_value_product(shift_value_product(pairs), subtract=True), pairs)


def test_weighted_covariance_and_gradients(gpu):
    values = torch.randn(7, 16, device='cuda', dtype=torch.float64, requires_grad=True)
    logits = torch.randn(5, 7, device='cuda', dtype=torch.float64, requires_grad=True)
    weights = logits.softmax(-1)
    received = shift_value_product(weights @ shift_value_product(values), subtract=True)
    a, b, _, _ = values.chunk(4, dim=-1)
    ma, mb, mc, md = (weights @ values).chunk(4, dim=-1)
    centered = (weights[:, :, None] * (a - ma[:, None]) * (b - mb[:, None])).sum(1)
    expected = torch.cat((ma, mb, mc + centered, md), dim=-1)
    torch.testing.assert_close(received, expected)
    probe = torch.randn_like(received)
    actual_grads = torch.autograd.grad((received * probe).sum(), (logits, values), retain_graph=True)
    reference_grads = torch.autograd.grad((expected * probe).sum(), (logits, values))
    for actual, reference in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual, reference)


def test_model_pair_cache_and_first_gradients(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, source_covariance=True), perturb=False)
    assert ConnectionConfig.from_checkpoint(asdict(model.config)) == model.config
    assert not model.value_embeds and not vanilla.value_embeds
    assert list(model.state_dict()) == list(vanilla.state_dict())
    ids = torch.randint(0, 256, (2, 16), device='cuda')
    with torch.no_grad():
        for name, p in vanilla.named_parameters():
            assert torch.equal(model.get_parameter(name), p)
        assert torch.equal(model(ids), vanilla(ids))
    model(ids, (ids + 1) % 256).backward()
    for block in model.blocks:
        grad = block.attn.c_proj.weight.grad
        assert grad.isfinite().all() and grad.abs().max() > 0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
        full = model(ids)
        changed = ids.clone()
        changed[:, 8:] = 13
        assert torch.equal(model(changed)[:, :8], full[:, :8])
        cache = KVCache(2, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        chunks = [model(ids[:, a:b].contiguous(), kv_cache=cache) for a, b in ((0, 7), (7, 8), (8, 16))]
        assert (torch.cat(chunks, 1) - full).norm() < .025 * full.norm()
        for block in model.blocks:
            block.attn.source_covariance = False
        assert not torch.equal(model(ids), full)
