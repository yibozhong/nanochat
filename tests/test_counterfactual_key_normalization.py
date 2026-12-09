import math
from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.counterfactual_key_normalization import calibrate_keys
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def explicit_scores(q, k, mode):
    width=q.size(-1)
    score=torch.einsum('bthd,bshd->bhts',q[..., :-1],k[..., :-1])/math.sqrt(width)
    bias=[]
    for j in range(k.size(1)):
        probes=[torch.zeros_like(k[:,j,:,0])]
        for lag in (1,2,4,8):
            value=probes[0] if j<lag else (q[:,j-lag,:,:-1]*k[:,j,:,:-1]).sum(-1)/math.sqrt(width)
            probes.append(value)
        bias.append(torch.logsumexp(torch.stack(probes),dim=0)-math.log(5))
    sign={'discount':-1.,'reward':1.,'neutral':0.}[mode]
    return score+sign*torch.stack(bias,-1).unsqueeze(2)


def test_reference_distributions_gradients_and_cached_chunks(gpu):
    q,k,v=[torch.randn(2,13,3,8,dtype=torch.float64,device='cuda',requires_grad=True) for _ in range(3)]
    mask=torch.ones(13,13,dtype=torch.bool,device='cuda').triu(1)
    for mode in ('discount','neutral','reward'):
        cq,ck,_=calibrate_keys(q,k,mode)
        scores=torch.einsum('bthd,bshd->bhts',cq,ck)/math.sqrt(8)
        expected=explicit_scores(q,k,mode)
        torch.testing.assert_close(scores,expected)
        def aggregate(a):
            return torch.einsum('bhts,bshd->bthd',a.masked_fill(mask,-torch.inf).softmax(-1),v)
        out,ref=aggregate(scores),aggregate(expected)
        upstream=torch.randn_like(out)
        for a,b in zip(torch.autograd.grad(out,(q,k,v),upstream),torch.autograd.grad(ref,(q,k,v),upstream)):
            torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
        history=None
        keys=[]
        for i,j in ((0,1),(1,4),(4,5),(5,13)):
            _,part,history=calibrate_keys(q[:,i:j],k[:,i:j],mode,history,save_history=True)
            keys.append(part)
        torch.testing.assert_close(torch.cat(keys,1),ck)


def test_vanilla_initialization_decoding_and_cache_forks(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,counterfactual_key_normalization=True),perturb=False)
    assert dict(model.named_parameters()).keys()==dict(vanilla.named_parameters()).keys()
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids,labels=inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full=model(ids)
        other=ids.clone()
        other[:,8:]=(other[:,8:]+17)%cfg.vocab_size
        assert torch.equal(full[:,:8],model(other)[:,:8])
        for mode in ('neutral','reward'):
            for block in model.blocks:
                block.attn.key_calibration_mode=mode
            assert not torch.equal(model(ids),full)
        for block in model.blocks:
            block.attn.key_calibration_mode='discount'
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        streamed=torch.cat([model(ids[:,i:j].contiguous(),kv_cache=cache)
                            for i,j in ((0,3),(3,5),(5,16))],dim=1)
        assert cache.get_pos()==16 and (streamed-full).norm()<.025*full.norm()
        single=KVCache(1,2,32,64,4,'cuda',torch.bfloat16)
        model(ids[:1,:7].contiguous(),kv_cache=single)
        cache.reset()
        assert not cache.key_query_history
        cache.prefill(single)
        assert len(cache.key_query_history)==4
        for layer,arr in single.key_query_history.items():
            assert torch.equal(cache.key_query_history[layer][1],arr[0])
            assert cache.key_query_history[layer].data_ptr()!=arr.data_ptr()
        fork_ids=ids.clone()
        fork_ids[1,:7]=ids[0,:7]
        result=model(fork_ids[:,7:].contiguous(),kv_cache=cache)
        ref=model(fork_ids)[:,7:]
        assert (result-ref).norm()<.025*ref.norm()
    loss=model(ids,labels)
    assert torch.isfinite(loss)
    loss.backward()
    for p in (model.blocks[0].attn.c_q.weight,model.blocks[-1].attn.c_k.weight,model.wte.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
