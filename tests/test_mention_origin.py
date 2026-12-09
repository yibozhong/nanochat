from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.gpt import apply_rotary_emb
from nanochat.mention_origin import mention_positions, query_rotations
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_nearest_earlier_token_is_row_and_prefix_local(gpu):
    ids = torch.tensor([[9, 2, 9, 9, 2, 8, 3], [2, 9, 8, 8, 3, 9, 2]], device='cuda')
    answer = torch.tensor([[0, 1, 0, 2, 1, 5, 6], [0, 1, 2, 2, 4, 1, 0]], device='cuda')
    for end in range(1, ids.size(1) + 1):
        assert torch.equal(mention_positions(ids[:, :end]), answer[:, :end])


def test_actual_rotary_logits_and_gradients_match_two_relative_distances(gpu):
    ids = torch.tensor([[8, 2, 1, 2, 8, 2]], device='cuda')
    prev = torch.tensor([0, 1, 2, 1, 0, 3], device='cuda')
    pos = torch.arange(ids.size(1), device='cuda')
    omega = torch.tensor([1., .37, .2, .07], device='cuda', dtype=torch.float64)
    angles = (pos[:, None] * omega)[None, :, None, :]
    cos, sin = angles.cos(), angles.sin()
    query_angles = query_rotations(ids, cos, sin)
    q, k = (torch.randn(1, ids.size(1), 2, 8, device='cuda', dtype=torch.float64, requires_grad=True)
            for _ in range(2))
    actual = torch.einsum('bihd,bjhd->bijh', apply_rotary_emb(q, *query_angles), apply_rotary_emb(k, cos, sin))
    # Independently construct a complex bilinear form from the two allowed relative offsets.
    origin = torch.stack((pos, prev, pos, prev), dim=-1)
    offset = (pos[None, :, None] - origin[:, None, :]) * omega
    cq = torch.complex(*q.chunk(2, dim=-1))
    ck = torch.complex(*k.chunk(2, dim=-1))
    expected = (cq[:, :, None] * ck.conj()[:, None] * torch.exp(1j * offset)[None, :, :, None]).real.sum(-1)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, (q, k), upstream), torch.autograd.grad(expected, (q, k), upstream)):
        torch.testing.assert_close(a, b)


def test_paired_model_prefix_cache_and_finite_gradients(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, mention_origin=True), perturb=False)
    ids = torch.tensor([[2, 7, 8, 2, 7, 8, 2, 5, 7, 2], [8, 3, 6, 6, 8, 3, 6, 5, 3, 8]], device='cuda')
    def cache(batch):
        return KVCache(batch, cfg.heads, cfg.sequence_length, cfg.width // cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
    with torch.no_grad():
        assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters()))
        assert all(torch.equal(weight, vanilla.get_parameter(name)) for name, weight in model.named_parameters())
        assert torch.equal(model(ids), vanilla(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.025)
            block.mlp.c_proj.weight.normal_(std=.025)
        vanilla.load_state_dict(model.state_dict())
        unique = torch.arange(10, device='cuda')[None, :].expand(2, -1).contiguous()
        assert torch.equal(model(unique), vanilla(unique))
        full = model(ids)
        assert not torch.equal(full[:, 3:], vanilla(ids)[:, 3:])
        changed = ids.clone()
        changed[:, 5:] = 2
        assert torch.equal(full[:, :5], model(changed)[:, :5])
        state = cache(2)
        chunks = [model(ids[:, lo:hi].contiguous(), kv_cache=state) for lo, hi in ((0,3), (3,4), (4,8), (8,10))]
        assert (torch.cat(chunks, 1)-full).norm() < .025 * full.norm()
        assert state.get_pos() == ids.size(1) and torch.equal(state.mention_ids, ids)
        state.reset()
        assert state.mention_ids is None and state.get_pos() == 0
        prompt = cache(1)
        model(ids[:1, :4].contiguous(), kv_cache=prompt)
        state.prefill(prompt)
        branches = ids.clone()
        branches[:, :4] = ids[:1, :4].clone()
        want = model(branches)[:, 4:]
        pred = model(branches[:, 4:].contiguous(), kv_cache=state)
        assert (pred-want).norm() < .025 * want.norm()
        assert torch.equal(prompt.mention_ids, ids[:1, :4])
    loss = model(ids[:, :-1].contiguous(), ids[:, 1:].contiguous())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.blocks[0].attn.c_q.weight.grad.abs().sum() > 0
