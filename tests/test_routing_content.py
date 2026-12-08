from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, build_connection_model, optimizer_for
from nanochat.engine import KVCache
from nanochat.gpt import flash_attn, norm


@pytest.mark.parametrize('r', [24, 64, 96])
def test_routing_content_streams(r):
    configure_attention('fa2')
    cfg = ConnectionConfig(width=64, heads=1, depth=3, sequence_length=32, vocab_size=128,
                           residual_projection_init='zero')
    torch.manual_seed(42)
    vanilla = build_connection_model(cfg).prepare()
    torch.manual_seed(42)
    model = build_connection_model(replace(cfg, routing_width=r)).prepare()
    d, layers = cfg.width, cfg.depth
    weights = dict(model.named_parameters())
    for name, weight in vanilla.named_parameters():
        if weights[name].shape == weight.shape:
            assert torch.equal(weights[name], weight), name
    assert sum(isinstance(m, torch.nn.Embedding) for m in model.modules()) == 1
    delta = layers*(3*r*d - 2*d*d)
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters()) == delta + r*d
    assert model_cost(model.config)['estimated_training_flops'] - model_cost(cfg)['estimated_training_flops'] == 6*cfg.sequence_length*delta
    opt, _ = optimizer_for(model)
    groups = {id(p):g for g in opt.param_groups for p in g['params']}
    assert all(groups[id(p)]['kind'] == 'muon' for name, p in weights.items() if 'routing_' in name)
    assert groups[id(model.blocks[-1].routing_write.weight)]['conditional']
    ids = torch.randint(0, cfg.vocab_size, (2,16), device='cuda')
    with torch.no_grad():
        content = model.wte(ids)
        routing = model.routing_init(content)
        assert routing.shape == (2,16,r)
        if r == d:
            assert torch.equal(content, routing)
        for block in model.blocks:
            assert torch.count_nonzero(block.routing_write.weight) == 0
            block.attn.c_proj.weight.normal_(std=.03)
            block.routing_write.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
        cos, sin = model.cos[:,:16], model.sin[:,:16]
        # Independent recurrence using explicit Q/K/V inputs and the existing attention kernel.
        for block in model.blocks:
            qk = norm(routing)
            c = norm(content)
            seen = {}
            handles = [layer.register_forward_pre_hook(lambda _, args, name=name: seen.update({name:args[0]}))
                       for name, layer in [('q',block.attn.c_q),('k',block.attn.c_k),('v',block.attn.c_v)]]
            new_c, new_r = block((content,routing),cos,sin)
            for handle in handles:
                handle.remove()
            for name in ('q','k'):
                torch.testing.assert_close(seen[name], qk)
            torch.testing.assert_close(seen['v'], c)
            out = block.attn.output_features(qk,None,(cos,sin),(-1,0),None,value_input=c)
            cp = content + block.attn.c_proj(out)
            torch.testing.assert_close(new_c, cp + block.mlp(norm(cp)))
            torch.testing.assert_close(new_r, routing + block.routing_write(out))
            content, routing = new_c, new_r
        with patch.object(flash_attn, 'flash_attn_func', wraps=flash_attn.flash_attn_func) as calls:
            logits = model(ids)
            assert calls.call_count == layers
        torch.testing.assert_close(logits, model.readout(norm(content)))
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+1) % cfg.vocab_size
        assert torch.equal(logits[:,:8],model(changed)[:,:8])
        cache = KVCache(2,cfg.heads,32,d//cfg.heads,layers,'cuda',torch.bfloat16)
        cached = torch.cat([model(chunk.contiguous(),kv_cache=cache) for chunk in ids.split(8,1)],1)
        assert cache.get_pos() == 16 and (cached-logits).norm() < .025*logits.norm()
    model(ids,ids.roll(-1,1)).backward()
    for name, p in model.named_parameters():
        if p is model.blocks[-1].routing_write.weight:
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
