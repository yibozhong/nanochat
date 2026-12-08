"""CUDA preflight for the paired FFN inputs, including ordinary generation."""
from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.gpt import norm
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_contrast_inputs_gradients_and_cache(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, ffn_attention_contrast=True), perturb=False)
    ids, targets = inputs()
    with torch.no_grad():
        weights = dict(model.named_parameters())
        assert weights.keys() == dict(vanilla.named_parameters()).keys()
        for name, ref in vanilla.named_parameters():
            assert torch.equal(weights[name], ref), name
        assert torch.equal(vanilla(ids), model(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        hidden = norm(model.wte(ids))
        cos, sin = model.cos[:, :ids.size(1)], model.sin[:, :ids.size(1)]
        for block in model.blocks:
            update = block.attention_branch(hidden, cos, sin)
            # Independent reference runs the full FFN expansion on each input.
            aligned = block.mlp.output_features(norm(hidden + update))
            opposed = block.mlp.output_features(norm(hidden - update))
            features = torch.cat((aligned.chunk(2, -1)[0], opposed.chunk(2, -1)[1]), dim=-1)
            expected = (hidden + update) + block.mlp.c_proj(features)
            hidden = block(hidden, cos, sin)
            torch.testing.assert_close(hidden, expected, rtol=.02, atol=.025)
        full = model(ids)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(full[:, :8], model(changed)[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        chunks = torch.cat([model(part.contiguous(), kv_cache=cache) for part in ids.split(8, dim=1)], dim=1)
        assert cache.get_pos() == ids.size(1)
        assert (full-chunks).norm() < .025 * full.norm()
    loss = model(ids, targets)
    loss.backward()
    for block in model.blocks:
        grads = [block.attn.c_proj.weight.grad, block.mlp.c_proj.weight.grad,
                 *block.mlp.c_fc.weight.grad.chunk(2, dim=0)]
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
