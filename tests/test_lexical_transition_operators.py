from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.lexical_transition_operators import RANK, transition_read
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def explicit(ids, features, bos):
    left, right = features.chunk(2, dim=-1)
    rows = []
    for b, tokens in enumerate(ids.tolist()):
        out = []
        for t, w in enumerate(tokens):
            start = max((j+1 for j in range(t+1) if tokens[j] == bos), default=0)
            past = [j for j in range(start+1, t)
                    if tokens[j] == w and bos not in tokens[j-1:j+2]]
            if len(past)<2 or t<=start:
                out.append(left[b,t]*0)
                continue
            x = left[b,[j-1 for j in past]]
            y = right[b,[j+1 for j in past]]
            # Fit independent ridge regressions with an unpenalized intercept.
            design = torch.stack((torch.ones_like(x), x),dim=-1).transpose(0,1)
            rhs = design.mT @ y.T.unsqueeze(-1)
            ridge = x.new_tensor([[0.,0.],[0.,1.]])
            coef = torch.linalg.solve(design.mT@design+ridge,rhs)
            out.append(coef[:,1,0]*(left[b,t-1]-x.mean(dim=0)))
        rows.append(torch.stack(out))
    return torch.stack(rows)


def test_prefix_matches_ridge_solves_and_causal_gradients(gpu):
    ids=torch.tensor([[3,5,3,6,3,2,3,8,3,5,7,3,4,3,2,3,5],
                      [7,2,2,2,4,2,4,2,4,2,4,2,4,2,4,2,4]],device='cuda')
    features=torch.randn(2,ids.size(1),10,device='cuda',dtype=torch.float64,requires_grad=True)
    actual=transition_read(ids,features,10,7)
    reference=explicit(ids,features,7)
    torch.testing.assert_close(actual,reference,rtol=1e-11,atol=1e-11)
    weights=torch.randn_like(actual)
    ga,=torch.autograd.grad((weights*actual).sum(),features,retain_graph=True)
    gb,=torch.autograd.grad((weights*reference).sum(),features)
    torch.testing.assert_close(ga,gb,rtol=1e-10,atol=1e-10)
    for t in (1,6,11,17):
        single=transition_read(ids[:,:t],features[:,:t],10,7,last_only=True)
        torch.testing.assert_close(single,actual[:,t-1:t],rtol=1e-11,atol=1e-11)
    prefix_grad,=torch.autograd.grad(actual[:,:6].sum(),features)
    assert torch.count_nonzero(prefix_grad[:,6:])==0
    assert torch.count_nonzero(actual)>0


def test_constant_input_or_outcome_has_no_linear_response(gpu):
    ids=torch.tensor([[1,2,1,2,1,3,1,2,1,2,1,2]],device='cuda')
    features=torch.randn(1,12,8,dtype=torch.float64,device='cuda')
    for part in (slice(None,4),slice(4,None)):
        fixed=features.clone()
        fixed[:,:,part]=2
        response = transition_read(ids, fixed, 8, 7)
        torch.testing.assert_close(response, torch.zeros_like(response), rtol=0, atol=1e-13)


def test_model_pair_cache_and_optimizer(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                         transition_bos_id=255,streams=1,residual_projection_init='zero')
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,lexical_transition_operators=True),perturb=False)
    inputs=torch.tensor([[255,4,7,5,7,6,7,9,7,8,7,255,5,7,5,7],
                         [2,2,2,5,2,6,2,4,2,8,2,9,2,7,2,4]], device='cuda')
    module=model.transition_operators
    with torch.no_grad():
        for name, param in vanilla.named_parameters():
            assert torch.equal(model.get_parameter(name),param)
        assert torch.equal(model(inputs),vanilla(inputs))
        module.write.weight.normal_(std=.03)
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full=model(inputs)
        changed=inputs.clone()
        changed[:,8:]=11
        assert torch.equal(model(changed)[:,:8],full[:,:8])
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        result=torch.cat([model(inputs[:,a:b].contiguous(),kv_cache=cache)
                          for a,b in [(0,6),(6,7),(7,16)]],dim=1)
        assert cache.get_pos()==inputs.size(1) and (result-full).norm()<.025*full.norm()
        cache.reset()
        assert cache.lexical_transitions is None
        parent=KVCache(1,2,16,64,4,'cuda',torch.bfloat16)
        model(inputs[:1,:7],kv_cache=parent)
        cache.prefill(parent)
        different=inputs[:,7:].contiguous()
        out=model(different,kv_cache=cache)
        combined=torch.cat((inputs[:1,:7].expand(2,-1),different),1)
        expect=model(combined)[:,7:]
        assert (out-expect).norm()<.025*expect.norm()
    assert not model.value_embeds
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in vanilla.parameters())==3*RANK*128
    assert model_cost(model.config)['additional_parameters']==3*RANK*128
    opt,_=optimizer_for(model)
    for parameter in module.parameters():
        group,=[g for g in opt.param_groups if any(p is parameter for p in g['params'])]
        assert group['kind']=='muon'
    model(inputs,(inputs+1)%256).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0 for p in module.parameters())
