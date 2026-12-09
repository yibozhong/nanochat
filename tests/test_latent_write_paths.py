from dataclasses import replace
from itertools import product

import pytest
import torch

from nanochat.latent_write_paths import initial_state, write
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def enumerate_histories(embedding, updates, ratios, switch):
    groups = ratios.size(-2)
    value0 = embedding.unflatten(-1, (groups, -1))
    masses, values = [], []
    for bits in product((0, 1), repeat=len(updates)):
        weight = torch.full_like(ratios[0], .5)
        value = value0
        for i, bit in enumerate(bits):
            if i:
                weight = weight * (switch if bits[i-1] != bit else 1-switch)
            if bit:
                weight = weight * ratios[i]
                value = value + 2*updates[i].unflatten(-1, (groups, -1))
        masses.append(weight)
        values.append(weight * value)
    def total(seq):
        return torch.stack(seq).sum(0)
    m0, m1 = total(masses[::2]), total(masses[1::2])
    v0, v1 = total(values[::2]), total(values[1::2])
    return ((v0+v1)/(m0+m1)).flatten(-2), (v1/m1-v0/m0).flatten(-2), m1/(m0+m1)


def test_enumerated_paths_and_gradients(gpu):
    x = torch.randn(2, 3, 12, dtype=torch.float64, device='cuda', requires_grad=True)
    f = torch.randn(5, *x.shape, dtype=x.dtype, device=x.device, requires_grad=True)
    odds = torch.randn(5, 2, 3, 2, 1, dtype=x.dtype, device=x.device).exp().requires_grad_()
    for mode, switch in [('smoothed', .125), ('independent', .5)]:
        state = initial_state(x, 2)
        for i in range(len(f)):
            state = write(state, f[i], odds[i], mode)
            expected = enumerate_histories(x, f[:i+1], odds[:i+1], switch)
            for got, ref in zip(state, expected):
                torch.testing.assert_close(got, ref)
        probe = torch.randn_like(x)
        def grad(output):
            return torch.autograd.grad((probe*output).sum(), (x, f, odds), retain_graph=True)
        for got, ref in zip(grad(state[0]), grad(expected[0])):
            torch.testing.assert_close(got, ref)
    state = write(initial_state(torch.zeros_like(x), 2), torch.ones_like(x), torch.ones_like(odds[0]), 'smoothed')
    for mode, expected in [('smoothed', 1.45), ('online', 1.0)]:
        value, _, _ = write(state, torch.zeros_like(x), torch.full_like(odds[0], 4), mode)
        torch.testing.assert_close(value, torch.full_like(x, expected))


def test_backbone_and_decoder(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=80,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,latent_write_paths=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,latent_write_paths=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    controls={id(b.path_controls) for b in model.blocks}
    opt,_=optimizer_for(model)
    group=next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids=torch.randint(0,256,(2,41),device='cuda')
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected=model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.path_controls' for i in range(cfg.depth)} and not unexpected
        for b in model.blocks:
            b.path_controls.normal_(std=.25)
        full=model(ids)
        alt=ids.clone()
        alt[:,10:]=(alt[:,10:]+7)%256
        assert torch.equal(full[:,:10],model(alt)[:,:10])
        def cache(b):
            return KVCache(b,2,80,64,3,'cuda',torch.bfloat16)
        kv=cache(2)
        chunks=[model(ids[:,a:b].contiguous(),kv_cache=kv) for a,b in [(0,1),(1,7),(7,41)]]
        assert kv.get_pos()==41 and (torch.cat(chunks,1)-full).norm()<.025*full.norm()
        first=cache(1)
        model(ids[:1,:11].contiguous(),kv_cache=first)
        kv.reset();kv.prefill(first)
        suffix=model(ids[:,11:].contiguous(),kv_cache=kv)
        joint=model(torch.cat((ids[:1,:11].expand(2,-1),ids[:,11:]),1))[:,11:]
        assert (suffix-joint).norm()<.025*joint.norm()
        for mode in ('plain','online','independent'):
            for b in model.blocks:
                b.path_mode=mode
            got=model(ids)
            assert not torch.equal(full,got)
            if mode=='plain':
                assert torch.equal(got,vanilla(ids))
        for b in model.blocks:
            b.path_mode='smoothed'
    loss=model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.path_controls.grad.norm()>0 for b in model.blocks)
