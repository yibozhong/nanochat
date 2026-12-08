"""Check the extra gradient path and per-token lifetime of FFN depth memory on GPU."""
from dataclasses import replace
import math

import torch
from torch.nn import functional as F

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.gpt import norm
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_depth_memory_path(gpu):
    cfg = ConnectionConfig(depth=3, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    plain = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, ffn_depth_memory=True), perturb=False)
    ids, targets = inputs()
    with torch.no_grad():
        for name, ref in plain.named_parameters():
            assert torch.equal(model.get_parameter(name), ref)
        assert torch.equal(model(ids), plain(ids))
        # Isolate the initial expansion's path to later layers. Its own down
        # projection is zero so vanilla has no loss gradient to this matrix.
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
        for block in model.blocks[1:]:
            block.mlp.c_proj.weight.normal_(std=.02)
        plain.load_state_dict(model.state_dict())
        h = norm(model.wte(ids))
        cos, sin = model.cos[:, :ids.size(1)], model.sin[:, :ids.size(1)]
        memory = None
        for block in model.blocks:
            h = h + block.attention_branch(h, cos, sin)
            projected = block.mlp.c_fc(norm(h))
            memory = projected if memory is None else (memory + projected) * math.sqrt(.5)
            h = h + block.mlp.c_proj(F.relu(memory).square())
        assert torch.equal(norm(h), model.hidden(ids))
        full = model(ids)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(full[:, :8], model(changed)[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        chunks = torch.cat([model(part.contiguous(), kv_cache=cache) for part in ids.split(8, dim=1)], dim=1)
        assert cache.get_pos() == ids.size(1) and (full-chunks).norm() < .025*full.norm()
    plain(ids, targets).backward()
    model(ids, targets).backward()
    assert plain.blocks[0].mlp.c_fc.weight.grad.count_nonzero() == 0
    for block in model.blocks:
        grad = block.mlp.c_fc.weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0
