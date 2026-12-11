from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig, mix_ffn_activations
from nanochat.engine import KVCache
from nanochat.gpt import norm
from test_momentum import gpu, inputs, make  # noqa: F401


def test_mix_matches_explicit_layer_attention_and_gradients(gpu):
    sources = tuple(torch.randn(2, 5, 13, device='cuda', requires_grad=True) for _ in range(4))
    mixed, weights = mix_ffn_activations(sources)
    bank = torch.stack(sources, dim=-2)
    scores = torch.einsum('btd,btld->btl', sources[-1], bank) / 13**0.5
    ref_weights = scores.softmax(-1)
    ref = torch.einsum('btl,btld->btd', ref_weights, bank)
    torch.testing.assert_close(weights, ref_weights)
    torch.testing.assert_close(mixed, ref)
    upstream = torch.randn_like(mixed)
    for got, expected in zip(torch.autograd.grad(mixed, sources, upstream),
                             torch.autograd.grad(ref, sources, upstream), strict=True):
        torch.testing.assert_close(got, expected)
    single, prob = mix_ffn_activations(sources[-1:])
    assert torch.equal(single, sources[-1]) and (prob == 1).all()


def test_only_final_down_projection_input_changes_and_cache_is_causal(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=True)
    trial = make(replace(cfg, ffn_depth_mix=True), perturb=False)
    trial.load_state_dict(vanilla.state_dict(), strict=True)
    ids, _ = inputs()
    with torch.no_grad():
        # Independently reconstruct the intervention using vanilla's matrices and nonzero residuals.
        cos, sin = vanilla.cos[:, :ids.size(1)], vanilla.sin[:, :ids.size(1)]
        h = norm(vanilla.wte(ids))
        bank = []
        states = []
        for i, block in enumerate(vanilla.blocks):
            h = h + block.attention_branch(h, cos, sin)
            activation = block.mlp.output_features(norm(h))
            bank.append(activation)
            if i + 1 == cfg.depth:
                keys = torch.stack(bank, dim=-2).float()
                weights = (keys * activation.unsqueeze(-2).float()).sum(-1).div(cfg.ffn_width**0.5).softmax(-1)
                activation = (keys * weights.unsqueeze(-1)).sum(-2).to(activation.dtype)
            h = h + block.mlp.c_proj(activation)
            states.append(h)
        trial.ffn_layer_sums = torch.zeros(cfg.depth, device='cuda')
        actual, layers = trial.backbone(norm(trial.wte(ids)), return_layers=True)
        torch.testing.assert_close(trial.ffn_layer_sums, weights.sum((0, 1)))
        trial.ffn_layer_sums = None
        torch.testing.assert_close(layers[:, :, :-1], torch.stack(states[:-1], dim=2), rtol=0, atol=0)
        torch.testing.assert_close(actual.float(), h.float(), rtol=.009, atol=.009)
        actual_logits = trial(ids)
        assert not torch.equal(actual_logits, vanilla(ids))
        changed = ids.clone()
        changed[:, 8:] = (ids[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(trial(changed)[:, :8], actual_logits[:, :8])
        cache = KVCache(ids.shape[0], cfg.heads, cfg.sequence_length, cfg.width//cfg.heads,
                        cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([trial(ids[:, i:i+1].contiguous(), kv_cache=cache)
                             for i in range(ids.size(1))], dim=1)
        assert cache.get_pos() == ids.size(1)
        assert (decoded - actual_logits).norm() < .025 * actual_logits.norm()
