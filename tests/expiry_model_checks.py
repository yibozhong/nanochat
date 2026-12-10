from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import inputs, make


def model_checks(flag):
    common = ConnectionConfig(depth=3, width=128, heads=2, sequence_length=32, vocab_size=256,
                              streams=1, writer_expiry=True, expiry_horizon_read=True, residual_projection_init='zero')
    model = make(replace(common, **{flag: True}), perturb=False)
    seed_all(42)
    plain = make(replace(common, writer_expiry=False, expiry_horizon_read=False), perturb=False)
    ids, labels = inputs()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in plain.parameters())
    assert extra == model_cost(model.config)['additional_parameters']
    with torch.no_grad():
        assert torch.equal(model(ids), plain(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.01)
            block.mlp.c_proj.weight.normal_(std=.01)
        model.horizon_gains.normal_(std=.15)
        full = model(ids)
        changed = ids.clone()
        changed[:,9:] = (changed[:,9:]+7) % common.vocab_size
        assert torch.equal(model(changed)[:,:9], full[:,:9])
        cache = KVCache(2, common.heads, 32, common.width//common.heads, common.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([model(ids[:,a:b].contiguous(), kv_cache=cache) for a,b in ((0,7),(7,8),(8,16))],1)
        assert cache.get_pos() == ids.shape[1] and (decoded-full).norm() < .025*full.norm()
    loss = model(ids, labels)
    loss.backward()
    for parameter in (model.expiry_controls, model.horizon_gains, model.blocks[0].mlp.c_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0
