"""Check the deadline bins independently of the rolling expiry queue."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.writer_expiry import horizon_read, permanent_read, write
from test_momentum import gpu, inputs, make


def test_reads_against_explicit_source_history(gpu):
    sites, tokens, groups, width = 10, 5, 2, 4
    def variable(*shape):
        return torch.randn(*shape, device='cuda', requires_grad=True)
    h = variable(tokens, groups*width)
    updates = variable(sites, tokens, groups*width)
    controls = variable(sites, groups, 2, width+1)
    gains = variable(sites, 2, groups*width)
    z = torch.zeros_like(h)
    state = (h, z, z, z, z)
    measured = []
    reference = []
    messages = []
    for u, gate, gain in zip(updates, controls, gains):
        state = write(state, u, gate)
        measured.append(horizon_read(state, gain))
        values = u.double().unflatten(-1, (groups, width))
        scaled = values / ((.25+values.square().mean(-1, keepdim=True))*width).sqrt()
        logits = torch.einsum('tgd,gkd->tgk', scaled, gate.double()[...,:-1]) + gate.double()[...,-1]
        short, conditional = logits.sigmoid().unbind(-1)
        medium = (1-short)*conditional
        def portion(frac):
            return (values*frac.unsqueeze(-1)).flatten(-2)
        messages.append((portion(short), portion(medium), portion(1-short-medium)))
        near, far = 2*gain.double().tanh()
        total = h.double()
        for age, (one, four, durable) in enumerate(reversed(messages), start=1):
            total = total + durable
            if age == 1:
                total = total + (1+near)*one
            if age <= 4:
                total = total + (1+(near if age == 4 else far))*four
        reference.append(total)
    measured.append(permanent_read(state))
    reference.append(h.double() + sum(m[2] for m in messages))
    reference, measured = torch.stack(reference), torch.stack(measured)
    torch.testing.assert_close(measured.double(), reference, atol=6e-6, rtol=2e-5)
    weight = torch.randn_like(measured)
    variables = (h, updates, controls, gains)
    got = torch.autograd.grad((measured*weight).sum(), variables)
    expected = torch.autograd.grad((reference*weight).sum(), variables)
    for actual, ref in zip(got, expected):
        torch.testing.assert_close(actual, ref, atol=8e-6, rtol=5e-5)


def test_plain_model_routing_cache_and_optimizer(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, writer_expiry=True, residual_projection_init='zero')
    parent = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, expiry_horizon_read=True), perturb=False)
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in parent.named_parameters():
            assert torch.equal(value, model.get_parameter(name))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        parent.load_state_dict({name: model.state_dict()[name] for name in parent.state_dict()})
        assert torch.equal(model(ids), parent(ids))
        model.horizon_gains.normal_(std=.4)
        full = model(ids)
        assert not torch.equal(full, parent(ids))
        other = ids.clone()
        other[:,8:] = (other[:,8:]+13) % cfg.vocab_size
        assert torch.equal(model(other)[:,:8], full[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded = torch.cat([model(ids[:,lo:hi].contiguous(), kv_cache=cache)
                             for lo,hi in ((0,7),(7,8),(8,16))], dim=1)
        assert cache.get_pos()==ids.size(1) and (decoded-full).norm() < .025*full.norm()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    delta = model_cost(model.config)['additional_parameters'] - model_cost(cfg)['additional_parameters']
    assert delta == model.horizon_gains.numel() == (2*cfg.depth-1)*2*cfg.width
    assert delta == sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in parent.parameters())
    opt, _ = optimizer_for(model)
    routing, = [g for g in opt.param_groups if any(p is model.horizon_gains for p in g['params'])]
    assert routing['kind']=='adamw' and routing['weight_decay']==0
    model(ids,labels).backward()
    for p in (model.expiry_controls, model.horizon_gains):
        assert torch.isfinite(p.grad).all() and p.grad.float().norm()>0
