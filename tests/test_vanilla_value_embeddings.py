"""GPU checks for the three paired vanilla VE recipes."""
from dataclasses import replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_chord_soft_scalar import scalar_config
from test_momentum import gpu, inputs, make


@pytest.mark.parametrize('recipe', ['vanilla_baseline', 'chord_scalar_bf16', 'chord_next_bf16'])
def test_value_embedding_path(recipe):
    if recipe == 'vanilla_baseline':
        cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    else:
        cfg = replace(scalar_config(), depth=4, heads=2, chord_six_controls=(
            'static' if recipe == 'chord_scalar_bf16' else 'learned_dynamic'), chord_update_based=True,
            residual_projection_init='zero')
    # Reference and VE see the same backbone and, when present, initial velocity.
    plain = make(cfg, perturb=False)
    seed_all(42)
    ve = make(replace(cfg, vanilla_value_embeddings=True), perturb=False)
    params = dict(ve.named_parameters())
    for name, ref in plain.named_parameters():
        assert torch.equal(ref, params[name]), name
    assert list(ve.value_embeds) == ['1', '3']
    opt, _ = optimizer_for(ve)
    groups = {id(p): g for g in opt.param_groups for p in g['params']}
    with torch.no_grad():
        # Activate the branches for the VE dependency test (formal init is zero).
        for i, (block, ref) in enumerate(zip(ve.blocks, plain.blocks)):
            for left, right in [(block.attn, ref.attn), (block.mlp, ref.mlp)]:
                left.c_proj.weight.normal_(std=.02)
                right.c_proj.weight.copy_(left.c_proj.weight)
            gate = block.attn.ve_gate
            assert (gate is not None) == (i % 2 == 1)
            if gate is not None:
                table = ve.value_embeds[str(i)].weight
                group = groups[id(table)]
                assert table.dtype == torch.bfloat16 and group['kind'] == 'adamw'
                assert group['initial_lr'] == .5 * groups[id(ve.wte.weight)]['initial_lr']
                assert group['weight_decay'] == .01 and groups[id(gate.weight)]['kind'] == 'muon'
                assert gate.weight.shape == (cfg.heads, 12) and (gate.weight >= 0).all() and (gate.weight <= .02).all()
    x,y = inputs()
    ve.eval()
    plain.eval()
    with torch.no_grad():
        active = ve(x)
        cache=KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunks = torch.cat([ve(x[:,:8].contiguous(), kv_cache=cache), ve(x[:,8:].contiguous(), kv_cache=cache)], 1)
        assert cache.get_pos() == x.shape[1] and (active-chunks).norm() < .025*active.norm()
        changed = x.clone()
        changed[:,8:] = (changed[:,8:]+1) % cfg.vocab_size
        assert torch.equal(active[:,:8], ve(changed)[:,:8])
        saved = [table.weight.clone() for table in ve.value_embeds.values()]
        for table in ve.value_embeds.values():
            table.weight.zero_()
        disabled = ve(x)
        assert torch.equal(disabled, plain(x)) and not torch.equal(active, disabled)
        for table, original in zip(ve.value_embeds.values(), saved):
            table.weight.copy_(original)
    ve.train()
    loss = ve(x,y)
    loss.backward()
    for index, table in ve.value_embeds.items():
        for weight in (table.weight, ve.blocks[int(index)].attn.ve_gate.weight):
            assert weight.grad is not None and torch.isfinite(weight.grad).all() and weight.grad.norm() > 0
