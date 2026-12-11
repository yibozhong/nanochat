from dataclasses import replace

import torch

from nanochat.attention_residuals import FFNActivationReader, reference_mix
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make  # noqa: F401


def test_shared_query_matches_attnres_values_and_gradients(gpu):
    reader = FFNActivationReader(64).cuda()
    sources = tuple(torch.randn(2, 5, 64, device='cuda', requires_grad=True) for _ in range(4))
    mixed, weights = reader(sources)
    bank = torch.stack(sources[:-1], dim=2).reshape(10, 3, 64)
    ref = reference_mix(sources[-1].reshape(10, 64), bank, reader.norm_weight, reader.proj_weight)
    torch.testing.assert_close(mixed, ref.view_as(mixed))
    upstream = torch.randn_like(mixed)
    params = (*sources, reader.norm_weight, reader.proj_weight)
    expected = torch.autograd.grad(ref, params, upstream.reshape_as(ref))
    for grad, ref_grad in zip(torch.autograd.grad(mixed, params, upstream), expected, strict=True):
        torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=2e-5)
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
    # Changing the last source must preserve the relative odds of the other layers.
    _, changed = reader((*sources[:-1], torch.randn_like(sources[-1])))
    torch.testing.assert_close(weights[..., 0] / weights[..., 1], changed[..., 0] / changed[..., 1])
    with torch.no_grad():
        reader.proj_weight.zero_()
        mixed, weights = reader(sources)
        torch.testing.assert_close(weights, torch.full_like(weights, .25))
        torch.testing.assert_close(mixed, torch.stack(sources).mean(0))


def test_last_down_projection_only_optimizer_causality_and_cache(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    base = make(cfg, perturb=False)
    seed_all(42)
    trial = make(replace(cfg, ffn_depth_mix=True, ffn_depth_mix_learned_query=True), perturb=False)
    assert all(torch.equal(value, trial.state_dict()[k]) for k, value in base.state_dict().items())
    assert all(b.depth_attention is None for b in trial.blocks[:-1])
    reader = trial.blocks[-1].depth_attention
    added = sum(p.numel() for p in trial.parameters()) - sum(p.numel() for p in base.parameters())
    assert added == 2 * cfg.ffn_width
    opt, _ = optimizer_for(trial)
    for parameter in reader.parameters():
        groups = [g for g in opt.param_groups if any(p is parameter for p in g['params'])]
        assert len(groups) == 1 and groups[0]['kind'] == 'adamw' and groups[0]['weight_decay'] == 0.
    ids, targets = inputs()
    with torch.no_grad():
        for vanilla, block in zip(base.blocks, trial.blocks, strict=True):
            for attr in ('attn', 'mlp'):
                w = getattr(vanilla, attr).c_proj.weight.normal_(std=.02)
                getattr(block, attr).c_proj.weight.copy_(w)
        from nanochat.gpt import norm
        h = norm(base.wte(ids))
        cos, sin = base.cos[:, :ids.size(1)], base.sin[:, :ids.size(1)]
        sources, states = [], []
        for i, block in enumerate(base.blocks):
            h = h + block.attention_branch(h, cos, sin)
            act = block.mlp.output_features(norm(h))
            sources.append(act)
            if i == len(base.blocks) - 1:
                history = torch.stack(sources[:-1], dim=2).flatten(0, 1)
                act = reference_mix(act.flatten(0, 1), history, reader.norm_weight, reader.proj_weight).view_as(act)
            h = h + block.mlp.c_proj(act)
            states.append(h)
        top, layers = trial.backbone(norm(trial.wte(ids)), return_layers=True)
        torch.testing.assert_close(layers[:, :, :-1], torch.stack(states[:-1], dim=2), rtol=0, atol=0)
        torch.testing.assert_close(top.float(), h.float(), rtol=.01, atol=.01)
        logits = trial(ids)
        changed = ids.clone()
        changed[:, 8:] = (ids[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(trial(changed)[:, :8], logits[:, :8])
        cache = KVCache(ids.size(0), cfg.heads, cfg.sequence_length, cfg.width // cfg.heads,
                        cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([trial(ids[:, i:i+1].contiguous(), kv_cache=cache) for i in range(ids.size(1))], dim=1)
        assert cache.get_pos() == ids.size(1)
        assert (decoded - logits).norm() < .025 * logits.norm()
    trial(ids, targets, dense=True).backward()
    assert reader.proj_weight.grad.isfinite().all() and reader.proj_weight.grad.abs().max() > 0
