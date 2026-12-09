"""Check depth signatures against the full list of preceding segment pairs."""
from dataclasses import replace
from itertools import combinations

import pytest
import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_area import initial_state, write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


@pytest.mark.parametrize('tokens,groups', [(5,3), (11,35)])
def test_all_segment_pairs_and_gradients(gpu, tokens, groups):
    path = torch.randn(7, tokens, groups, 4, device='cuda', requires_grad=True)
    queries = torch.randn(6, 2, groups, 4, device='cuda', requires_grad=True)
    state = initial_state(path[0].flatten(-2))
    actual, oracle = [], []
    pairs = list(combinations(range(4), 2))

    for n, query in enumerate(queries, 2):
        state = write(state, path[n-1].flatten(-2), query)
        observed, endpoint, packed_area, energy = state
        segments = path[:n].double()
        tip = segments.sum(0)
        second = torch.zeros(*tip.shape, 4, device='cuda', dtype=torch.double)
        for i, j in combinations(range(n), 2):
            second = second + segments[j].unsqueeze(-1)*segments[i].unsqueeze(-2)
        skew = 0.5*(second - second.transpose(-1, -2))
        power = segments.square().mean(-1, keepdim=True).sum(0)
        offset, gain = query.double().unbind()
        probe = offset + gain*tip / (0.0025 + tip.square().mean(-1, keepdim=True)).sqrt()
        read = tip + 0.5*(skew @ probe.unsqueeze(-1)).squeeze(-1)/(0.0025 + power).sqrt()
        torch.testing.assert_close(packed_area.movedim(0,-1).double(), torch.stack([skew[...,j,i] for i,j in pairs], -1),
                                   rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(endpoint.double(), tip.flatten(-2), rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(energy.double(), power, rtol=2e-6, atol=1e-6)
        actual.append(observed)
        oracle.append(read.flatten(-2))

    actual, oracle = torch.stack(actual), torch.stack(oracle)
    torch.testing.assert_close(actual.double(), oracle, rtol=2e-5, atol=1e-5)
    weights = torch.randn_like(actual)
    for got, want in zip(torch.autograd.grad((actual*weights).sum(), (path, queries)),
                         torch.autograd.grad((oracle*weights).sum(), (path, queries))):
        torch.testing.assert_close(got, want, rtol=3e-5, atol=1e-5)


def test_exchange_and_collinear_writes(gpu):
    a, b = torch.eye(4, device='cuda')[:2].split(1)
    controls = torch.ones(2, 1, 4, device='cuda')
    ab = write(initial_state(a), b, controls)
    ba = write(initial_state(b), a, controls)
    assert torch.equal(ab[1], ba[1]) and torch.equal(ab[3], ba[3])
    assert torch.equal(ab[2], -ba[2]) and not torch.equal(ab[0], ba[0])
    straight = write(initial_state(a), 3*a, controls)
    assert straight[2].count_nonzero() == 0 and torch.equal(straight[0], 4*a)


def test_decoder_backbone_cache_causality_and_parameters(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    parent=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,depth_area=True),perturb=False)
    ids,labels=inputs()
    with torch.no_grad():
        for name,value in parent.named_parameters():
            assert torch.equal(model.get_parameter(name),value)
        assert torch.equal(model(ids),parent(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        model.area_controls.normal_(std=.12)
        logits=model(ids)
        changed=ids.clone()
        changed[:,8:] = (changed[:,8:]+13)%cfg.vocab_size
        assert torch.equal(model(changed)[:,:8],logits[:,:8])
        cache=KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded=torch.cat([model(ids[:,lo:hi].contiguous(),kv_cache=cache)
                           for lo,hi in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==ids.size(1) and (decoded-logits).norm()<.025*logits.norm()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    extra=sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())
    assert model_cost(model.config)['additional_parameters']==extra==4*cfg.depth*cfg.width
    opt,_=optimizer_for(model)
    group,=[g for g in opt.param_groups if any(p is model.area_controls for p in g['params'])]
    assert group['kind']=='adamw' and group['weight_decay']==0
    model(ids,labels).backward()
    grad=model.area_controls.grad
    assert torch.isfinite(grad).all() and grad.abs().sum((-2,-1)).min()>0
