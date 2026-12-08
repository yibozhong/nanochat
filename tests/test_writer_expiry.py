"""Check lifetime bookkeeping against all historical writes, and the actual VE decoder."""
from dataclasses import replace

import pytest
import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.writer_expiry import permanent_read, write
from test_momentum import gpu, inputs, make


def test_every_read_and_gradient_match_literal_lifetime_sums(gpu):
    n, tokens, groups, width = 9, 5, 2, 6
    initial = torch.randn(tokens,groups*width,device='cuda',requires_grad=True)
    updates = torch.randn(n,tokens,groups*width,device='cuda',requires_grad=True)
    controls = torch.randn(n,groups,2,width+1,device='cuda',requires_grad=True)
    zero = torch.zeros_like(initial)
    state = (initial,zero,zero,zero,zero)
    measured = []
    for update,control in zip(updates,controls):
        state = write(state,update,control)
        measured.append(state[0])
    measured.append(permanent_read(state))

    values = updates.double().unflatten(-1,(groups,width))
    unit = values / ((values.square().mean(-1,keepdim=True) + .25)*width).sqrt()
    weights = controls.double()
    logits = torch.einsum('ntgd,ngkd->ntgk',unit,weights[...,:-1]) + weights[:,None,:,:,-1]
    short, conditional = logits.sigmoid().unbind(-1)
    middle = (1-short)*conditional
    lasting = 1-short-middle
    expected = []
    for end in range(1,n+1):
        age = (end-torch.arange(end,device='cuda'))[:,None,None]
        survival = lasting[:end] + short[:end]*(age<=1) + middle[:end]*(age<=4)
        expected.append(initial.double() + (survival.unsqueeze(-1)*values[:end]).sum(0).flatten(-2))
    expected.append(initial.double() + (lasting.unsqueeze(-1)*values).sum(0).flatten(-2))
    measured = torch.stack(measured)
    expected = torch.stack(expected)
    torch.testing.assert_close(measured.double(),expected,rtol=3e-5,atol=3e-6)
    probe = torch.randn_like(measured)
    variables = (initial,updates,controls)
    actual = torch.autograd.grad((measured*probe).sum(),variables)
    reference = torch.autograd.grad((expected*probe).sum(),variables)
    for left,right in zip(actual,reference):
        torch.testing.assert_close(left,right,rtol=5e-5,atol=5e-6)


@pytest.mark.parametrize('use_ve', [False, True])
def test_pair_initialization_causality_cache_and_optimizer(gpu, use_ve):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,vanilla_value_embeddings=use_ve,residual_projection_init='zero')
    parent = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,writer_expiry=True),perturb=False)
    ids,labels = inputs()
    with torch.no_grad():
        for name,ref in parent.named_parameters():
            assert torch.equal(ref,model.get_parameter(name)),name
        assert torch.equal(model(ids),parent(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        active = model(ids)
        suffix = ids.clone()
        suffix[:,8:] = (suffix[:,8:]+13) % cfg.vocab_size
        assert torch.equal(model(suffix)[:,:8],active[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded = torch.cat([model(ids[:,lo:hi].contiguous(),kv_cache=cache)
                             for lo,hi in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==ids.size(1) and (decoded-active).norm() < .025*active.norm()
    cost = model_cost(model.config); other = model_cost(cfg)
    assert bool(model.value_embeds) == use_ve
    assert any(b.attn.ve_gate is not None for b in model.blocks) == use_ve
    assert cost['value_embedding_parameters']==other.get('value_embedding_parameters', 0)
    assert cost['additional_parameters']-other.get('additional_parameters', 0)==model.expiry_controls.numel()
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())==model.expiry_controls.numel()
    opt,_ = optimizer_for(model)
    routing, = [group for group in opt.param_groups if any(p is model.expiry_controls for p in group['params'])]
    assert routing['kind']=='adamw' and routing['weight_decay']==0
    model(ids,labels).backward()
    for param in (model.expiry_controls,*model.value_embeds.parameters()):
        assert torch.isfinite(param.grad).all() and param.grad.float().norm()>0
