from dataclasses import replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.residual_hysteresis import advance, yield_radius
from test_momentum import gpu, make


def test_moving_interval_reference_and_gradients(gpu):
    seed_all(42)
    settings = dict(device='cuda', dtype=torch.float64, requires_grad=True)
    increments = torch.randn(9, 13, **settings)
    initial = torch.randn(13, **settings)
    raw_radius = torch.randn(13, **settings)
    gains = torch.randn_like(increments, requires_grad=True)
    r = yield_radius(raw_radius)
    state = (initial, initial, torch.zeros_like(initial))
    # The irreversible part is the nearest feasible point to the previous
    # irreversible part in the moving interval around the ordinary sum.
    cumulative = committed = initial
    objective = reference = 0.
    for i, increment in enumerate(increments):
        state = advance(state, increment, r, gains[i])
        cumulative = cumulative + increment
        committed = torch.maximum(cumulative-r, torch.minimum(cumulative+r, committed))
        expected = cumulative + gains[i].tanh() * (cumulative-committed)
        torch.testing.assert_close(state[0], expected)
        torch.testing.assert_close(state[2], cumulative-committed)
        weights = torch.randn_like(initial)
        objective = objective + (state[0]*weights).sum()
        reference = reference + (expected*weights).sum()
    inputs = (initial, increments, raw_radius, gains)
    grads = torch.autograd.grad(objective, inputs, retain_graph=True)
    for a, b in zip(grads, torch.autograd.grad(reference, inputs)):
        torch.testing.assert_close(a, b)

    def history(updates, mode='history'):
        zero = torch.zeros(1, device='cuda', dtype=torch.float64)
        state = (zero, zero, zero)
        for f in updates:
            state = advance(state, zero+f, zero+.5, zero+1., mode)
        return state
    for order in ([1.,-1.], [-1.,1.]):
        assert history(order)[2].item() == order[-1]*.5
        assert history(order, 'endpoint')[0].item() == history(order, 'plain')[0].item()
    assert history([1.,-.75,.75])[2].item() == history([1.])[2].item()
    assert history([.4,-.4])[2].item() == 0.


def test_backbone_and_incremental_decode(gpu):
    config = ConnectionConfig(depth=3, width=128, heads=2, sequence_length=80,
                              vocab_size=256, streams=1, residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(config, residual_hysteresis=True, vanilla_value_embeddings=True)
    seed_all(42)
    vanilla = make(config, perturb=False)
    seed_all(42)
    model = make(replace(config, residual_hysteresis=True), perturb=False)
    for name, p in vanilla.named_parameters():
        assert torch.equal(p, model.get_parameter(name))
    controls = {id(model.hysteresis_radius), id(model.hysteresis_gains)}
    opt, _ = optimizer_for(model)
    group = next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids = torch.randint(0, 256, (2,41), device='cuda')
    with torch.no_grad():
        assert torch.equal(model(ids), vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.05)
            b.mlp.c_proj.weight.normal_(std=.05)
        missing, unexpected = model.load_state_dict(vanilla.state_dict(), strict=False)
        assert not unexpected and set(missing)=={'hysteresis_gains','hysteresis_radius'}
        full = model(ids)
        changed = ids.clone()
        changed[:,10:] = (changed[:,10:]+7)%256
        assert torch.equal(full[:,:10], model(changed)[:,:10])
        def cache(batch):
            return KVCache(batch,2,80,64,3,'cuda',torch.bfloat16)
        kv = cache(2)
        chunks = [model(ids[:,a:b].contiguous(), kv_cache=kv) for a,b in [(0,1),(1,7),(7,41)]]
        assert kv.get_pos()==41 and (torch.cat(chunks,1)-full).norm() < .025*full.norm()
        one = cache(1)
        model(ids[:1,:11].contiguous(), kv_cache=one)
        kv.reset()
        kv.prefill(one)
        suffix = model(ids[:,11:].contiguous(), kv_cache=kv)
        together = model(torch.cat((ids[:1,:11].expand(2,-1),ids[:,11:]),1))[:,11:]
        assert (suffix-together).norm() < .025*together.norm()
        for mode in ('endpoint','recent','plain'):
            model.hysteresis_mode = mode
            value = model(ids)
            assert not torch.equal(full, value)
            if mode == 'plain':
                assert torch.equal(value, vanilla(ids))
        model.hysteresis_mode = 'history'
    loss = model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.hysteresis_gains.grad.norm() > 0 and model.hysteresis_radius.grad.norm() > 0
