from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.prefix_frame_ffn import prefix_normals, reflect
from test_momentum import gpu, inputs, make


def test_frame_matches_dense_prefix_operator_and_gradients(gpu):
    source = torch.randn(2, 7, 24, device='cuda', dtype=torch.float64, requires_grad=True)
    x = torch.randn_like(source, requires_grad=True)
    normal = prefix_normals(source)
    actual = reflect(x, normal)
    eye = torch.eye(8, device=x.device, dtype=x.dtype)
    expected = []
    for t in range(x.size(1)):
        v = x[:, t].reshape(2, 3, 8, 1)
        if t:
            prior = source[:, :t].sum(1).reshape(2, 3, 8)
            delta = eye[0] - prior / prior.norm(dim=-1, keepdim=True)
            outer = delta.unsqueeze(-1) @ delta.unsqueeze(-2)
            matrix = eye - 2 * outer / delta.square().sum(-1)[..., None, None]
            v = matrix @ v
        expected.append(v.reshape(2, 24))
    ref = torch.stack(expected, 1)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(reflect(actual, normal), x)
    upstream = torch.randn_like(x)
    a = torch.autograd.grad(actual, (source, x), upstream)
    b = torch.autograd.grad(ref, (source, x), upstream)
    for measured, oracle in zip(a, b):
        torch.testing.assert_close(measured, oracle)
    assert torch.count_nonzero(a[0][:, -1]) == 0
    assert a[0][:, 0].abs().sum() > 0


def test_canonical_axis_and_degenerate_prefix(gpu):
    source = torch.zeros(1, 6, 8, device='cuda', dtype=torch.float64)
    source[0, 0, 0] = 1
    source[0, 1, 0] = -1
    source[0, 2, 0] = -2
    source[0, 3, 1] = 3
    source.requires_grad_()
    n = prefix_normals(source)
    assert torch.equal(n[:, :3], torch.zeros_like(n[:, :3]))
    prior = torch.cat((source[:, :1] * 0, source[:, :-1].cumsum(1)), dim=1)
    aligned = reflect(prior, n)
    torch.testing.assert_close(aligned[..., 0], prior.norm(dim=-1))
    torch.testing.assert_close(aligned[..., 1:], torch.zeros_like(aligned[..., 1:]))
    reflect(torch.ones_like(source), n).sum().backward()
    assert torch.isfinite(source.grad).all()


def test_packed_model_gradients_and_causal_cache(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, prefix_frame_ffn=True), perturb=False)
    ids, labels = inputs()
    def cache(batch):
        return KVCache(batch, cfg.heads, 32, 64, cfg.depth, 'cuda', torch.bfloat16)
    with torch.no_grad():
        assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters()))
        assert all(torch.equal(p, vanilla.get_parameter(k)) for k, p in model.named_parameters())
        assert torch.equal(model(ids), vanilla(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        vanilla.load_state_dict(model.state_dict())
        full = model(ids)
        base = vanilla(ids)
        assert torch.equal(full[:, :1], base[:, :1]) and not torch.equal(full[:, 1:], base[:, 1:])
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 13) % cfg.vocab_size
        assert torch.equal(full[:, :8], model(changed)[:, :8])
        state = cache(2)
        parts = [model(ids[:, a:b].contiguous(), kv_cache=state) for a, b in ((0,4),(4,5),(5,16))]
        assert (torch.cat(parts, 1)-full).norm() < .025 * full.norm()
        assert state.frame_sum.shape == (2, 1, cfg.width)
        state.reset()
        assert state.frame_sum is None and state.get_pos() == 0
        prompt = cache(1)
        model(ids[:1, :5].contiguous(), kv_cache=prompt)
        state.prefill(prompt)
        branches = ids.clone()
        branches[:, :5] = ids[:1, :5].clone()
        expected = model(branches)[:, 5:]
        actual = model(branches[:, 5:].contiguous(), kv_cache=state)
        assert (actual-expected).norm() < .025 * expected.norm()
        assert prompt.get_pos() == 5 and state.get_pos() == 16
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    cost = model_cost(model.config)
    assert cost['estimated_training_flops'] > model_cost(cfg)['estimated_training_flops']
    loss = model(ids, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.wte.weight.grad.abs().sum() > 0
