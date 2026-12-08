"""Compare the depth update to a two-state HMM and verify language-model integration."""
from dataclasses import replace

import torch

from nanochat.belief_transition import belief_step
from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_transition_matches_two_state_forward_filter(gpu):
    h = torch.linspace(-11.,11.,80,device='cuda').reshape(2,5,8).requires_grad_()
    a = (torch.randn_like(h)*2).requires_grad_()
    u = torch.randn_like(h,requires_grad=True)
    raw = torch.randn(8,device='cuda',requires_grad=True)
    actual = belief_step(h,u,a,raw)
    # Independent double-precision update: form both rows of the Markov
    # matrix, multiply the prior into it, then apply the emission likelihood.
    q = a.double().sigmoid()
    rate = .02 + .46*raw.double().sigmoid()
    p01,p10 = rate*q,rate*(1-q)
    rows = torch.stack((torch.stack((1-p01,p01),-1),torch.stack((p10,1-p10),-1)),-2)
    p = h.double().sigmoid()
    predicted = (torch.stack((1-p,p),-1).unsqueeze(-2) @ rows).squeeze(-2)
    likelihood = torch.stack((torch.ones_like(p),u.double().exp()),-1)
    posterior = predicted*likelihood
    reference = posterior[...,1].log() - posterior[...,0].log()
    torch.testing.assert_close(actual.double(),reference,rtol=1e-5,atol=3e-6)
    probe = torch.randn_like(h)
    grads = torch.autograd.grad((actual*probe).sum(),(h,u,a,raw))
    refs = torch.autograd.grad((reference*probe).sum(),(h,u,a,raw))
    for measured,expected in zip(grads,refs):
        torch.testing.assert_close(measured,expected,rtol=5e-4,atol=5e-6)
    assert torch.equal(belief_step(h,torch.zeros_like(h),h,raw),h)


def test_identity_then_active_causal_model(gpu):
    cfg = ConnectionConfig(depth=3,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    plain = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,lexical_belief_transition=True),perturb=False)
    ids,targets = inputs()
    with torch.no_grad():
        for name,ref in plain.named_parameters():
            assert torch.equal(ref,model.get_parameter(name)),name
        assert torch.equal(plain(ids),model(ids))
        model.belief_offsets.weight.normal_(std=.4)
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        active = model(ids)
        suffix = ids.clone()
        suffix[:,8:] = (suffix[:,8:]+11)%cfg.vocab_size
        assert torch.equal(model(suffix)[:,:8],active[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunks = torch.cat((model(ids[:,:8].contiguous(),kv_cache=cache),
                            model(ids[:,8:].contiguous(),kv_cache=cache)),1)
        assert (chunks-active).norm() < .025*active.norm() and cache.get_pos()==ids.size(1)
    expected = model_cost(model.config)['additional_parameters']
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in plain.parameters())==expected
    opt,_ = optimizer_for(model)
    groups = {id(p):g for g in opt.param_groups for p in g['params']}
    assert groups[id(model.belief_offsets.weight)]['initial_lr']==.5*groups[id(model.wte.weight)]['initial_lr']
    assert groups[id(model.belief_rates)]['kind']=='adamw' and groups[id(model.belief_rates)]['weight_decay']==0
    model(ids,targets).backward()
    for p in (model.belief_offsets.weight,model.belief_rates):
        assert torch.isfinite(p.grad).all() and p.grad.float().norm()>0
