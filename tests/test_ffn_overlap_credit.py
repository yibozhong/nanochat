from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig, allocate_pair_response
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_pair_credit_and_backward_against_both_arrival_orders(gpu):
    response = torch.tensor([[0., 0., 1., 4., 3., 0., 5., 2., 4., 1.]],
                            device='cuda', dtype=torch.float64, requires_grad=True)
    left, right = response.chunk(2, dim=-1)
    maximum = torch.maximum(left, right)
    left_first = torch.cat((left, maximum - left), dim=-1)
    right_first = torch.cat((maximum - right, right), dim=-1)
    reference = (left_first + right_first) / 2
    actual = allocate_pair_response(response)
    torch.testing.assert_close(actual, reference)
    weights = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, response, weights)[0],
                               torch.autograd.grad(reference, response, weights)[0])
    a, b = actual.chunk(2, dim=-1)
    torch.testing.assert_close(a + b, maximum)
    torch.testing.assert_close(a - b, left - right)
    a, b = allocate_pair_response(response, proportional=True).chunk(2, dim=-1)
    torch.testing.assert_close(a + b, maximum, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a * right, b * left, atol=1e-6, rtol=1e-6)


def test_paired_model_parameters_causal_cache_and_gradients(gpu):
    config = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32,
                              vocab_size=256, streams=1, residual_projection_init='zero')
    vanilla = make(config, perturb=False)
    seed_all(42)
    candidate = make(replace(config, ffn_overlap_credit=True), perturb=False)
    assert dict(candidate.named_parameters()).keys() == dict(vanilla.named_parameters()).keys()
    for name, param in candidate.named_parameters():
        assert torch.equal(param, vanilla.get_parameter(name))
    assert not candidate.value_embeds and all(b.attn.ve_gate is None for b in candidate.blocks)
    ids, targets = inputs()
    with torch.no_grad():
        assert torch.equal(candidate(ids), vanilla(ids))
        for block in candidate.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        vanilla.load_state_dict(candidate.state_dict(), strict=True)
        full = candidate(ids)
        ordinary = vanilla(ids)
        assert not torch.equal(full, ordinary)
        for block in candidate.blocks:
            block.overlap_allocation = None
        assert torch.equal(candidate(ids), ordinary)
        for block in candidate.blocks:
            block.overlap_allocation = 'proportional'
        proportional = candidate(ids)
        assert torch.isfinite(proportional).all() and not torch.equal(proportional, full)
        for block in candidate.blocks:
            block.overlap_allocation = 'equal'
        altered = ids.clone()
        altered[:, 8:] = (altered[:, 8:] + 17) % config.vocab_size
        assert torch.equal(candidate(altered)[:, :8], full[:, :8])
        cache = KVCache(2, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        cached = torch.cat([candidate(ids[:, i:j].contiguous(), kv_cache=cache)
                            for i, j in ((0, 7), (7, 8), (8, 16))], dim=1)
        assert cache.get_pos() == 16 and (cached - full).norm() < .025 * full.norm()
    loss = candidate(ids, targets)
    assert torch.isfinite(loss)
    loss.backward()
    for block in candidate.blocks:
        for param in (block.mlp.c_fc.weight, block.mlp.c_proj.weight, block.attn.c_q.weight):
            assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
