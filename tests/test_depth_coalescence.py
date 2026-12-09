"""Compare the streaming bank and its VJP to literal historical source memberships."""
from dataclasses import replace
import math

import torch
import pytest

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_coalescence import initial_state, write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


@pytest.mark.parametrize('tokens',[7,8])
def test_streaming_partitions_reads_and_derivatives(gpu, tokens):
    groups, width, sites = 2, 8, 9
    hist = torch.randn(sites+1,tokens,groups,width,device='cuda',requires_grad=True)
    queries = torch.randn(sites,groups,width,device='cuda',requires_grad=True)
    state = initial_state(hist[0].flatten(-2),groups)
    membership = [[[ [0] ] for _ in range(groups)] for _ in range(tokens)]
    actual, reference = [], []
    choices = set()
    for j,query in enumerate(queries):
        state = write(state,hist[j+1].flatten(-2),query)
        readout,sums,counts = state
        actual.append(readout)
        rows = []
        for token in range(tokens):
            heads = []
            for head in range(groups):
                members = membership[token][head]
                members.append([j+1])
                values = hist[:,token,head].double()
                def mean(ids):
                    return values[ids].mean(0)
                if len(members)>3:
                    with torch.no_grad():
                        costs=[len(a)*len(b)/(len(a)+len(b))*(mean(a)-mean(b)).square().mean().item()
                               for a,b in zip(members,members[1:])]
                    pos = min(range(3),key=costs.__getitem__)
                    choices.add(pos)
                    members[pos:pos+2]=[members[pos]+members[pos+1]]
                pad = 3-len(members)
                assert counts[token,head].tolist()==[0]*pad+[len(ids) for ids in members]
                centers = torch.stack([mean(ids) for ids in members])
                mass = centers.new_tensor([len(ids) for ids in members])
                torch.testing.assert_close(sums[token,head,pad:].double(),centers*mass[:,None],
                                           atol=2e-6,rtol=1e-5)
                unit = centers / (.0025+centers.square().mean(-1,keepdim=True)).sqrt()
                score = unit@query[head].double()/math.sqrt(width)
                weights = (score+mass.log()).softmax(0)
                heads.append((weights[:,None]*centers).sum(0)*mass.sum())
            rows.append(torch.cat(heads))
        reference.append(torch.stack(rows))
    assert choices=={0,1,2}
    actual, reference = torch.stack(actual), torch.stack(reference)
    torch.testing.assert_close(actual.double(),reference,atol=8e-6,rtol=2e-5)
    probe = torch.randn_like(actual)
    got = torch.autograd.grad((actual*probe).sum(), (hist,queries))
    oracle = torch.autograd.grad((reference*probe).sum(), (hist,queries))
    for a,b in zip(got,oracle):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=4e-5)


def test_decoder_backbone_cache_causality_and_parameters(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    parent=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,depth_coalescence=True),perturb=False)
    ids,labels=inputs()
    with torch.no_grad():
        for name,value in parent.named_parameters():
            assert torch.equal(model.get_parameter(name),value)
        assert torch.equal(model(ids),parent(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        model.coalescence_queries.normal_(std=.12)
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
    assert model_cost(model.config)['additional_parameters']==extra==2*cfg.depth*cfg.width
    opt,_=optimizer_for(model)
    group,=[g for g in opt.param_groups if any(p is model.coalescence_queries for p in g['params'])]
    assert group['kind']=='adamw' and group['weight_decay']==0
    model(ids,labels).backward()
    grad=model.coalescence_queries.grad
    assert torch.isfinite(grad).all() and grad.abs().sum((-2,-1)).min()>0
