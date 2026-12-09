from dataclasses import replace
from itertools import product
import math

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.event_age_ffn import HORIZONS, age_features
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_last_event_distribution_and_gradient(gpu):
    log_q = -torch.rand(2,76,3, device='cuda',dtype=torch.float64)*.15
    log_q.requires_grad_()
    q = log_q.exp()
    for mode in ('recent','uniform','reverse'):
        features = age_features(log_q,0,mode)
        for horizon,feature in zip(HORIZONS,features):
            expected = []
            for t in range(q.size(1)):
                window = q[:,max(0,t-64):t]
                n = min(horizon,window.size(1))
                if not n:
                    probability = torch.ones_like(q[:,0])
                elif mode == 'uniform':
                    probability = window.prod(1)**(n/window.size(1))
                elif mode == 'reverse':
                    probability = window[:,:n].prod(1)
                else:
                    probability = window[:,-n:].prod(1)
                expected.append(probability - (15/16)**n)
            reference = torch.stack(expected,dim=1)
            torch.testing.assert_close(feature, reference)
            probe = torch.randn_like(feature)
            def grad(v):
                return torch.autograd.grad((v*probe).sum(),log_q,retain_graph=True)[0]
            torch.testing.assert_close(grad(feature),grad(reference))
        torch.testing.assert_close(features[-1], age_features(log_q,0,'recent')[-1])
    # Enumerate the last true event in all five-Bernoulli histories.
    seq=q[0,:5,0]
    last_four = 0.
    for outcome in product((False,True),repeat=5):
        prob=math.prod(1-v if event else v for v,event in zip(seq,outcome))
        if not any(outcome[-4:]):
            last_four += prob
    torch.testing.assert_close(age_features(log_q,0,'recent')[0][0,5,0]+(15/16)**4,last_four)
    t=70
    truncated = age_features(log_q[:,t-64:],64,'recent')
    for short,full in zip(truncated,age_features(log_q,0,'recent')):
        torch.testing.assert_close(short,full[:,t:])


def test_seed_controls_causality_and_decoder_history(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=112,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,event_age_ffn=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,event_age_ffn=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    opt,_=optimizer_for(model)
    age_params={id(b.age_gains) for b in model.blocks}
    group=next(g for g in opt.param_groups if any(id(p) in age_params for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==age_params
    ids=torch.randint(0,256,(2,87),device='cuda')
    def new_cache(batch):
        return KVCache(batch,2,112,64,4,'cuda',torch.bfloat16)
    with torch.no_grad():
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected=model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.age_gains' for i in range(cfg.depth)} and not unexpected
        assert torch.equal(vanilla(ids),model(ids))
        for b in model.blocks:
            b.age_gains.normal_(std=.6)
        full=model(ids)
        changed=ids.clone()
        changed[:,40:]=(changed[:,40:]+1)%256
        assert torch.equal(full[:,:40],model(changed)[:,:40])
        cache=new_cache(2)
        chunks=[model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,7),(7,69),(69,87))]
        assert cache.get_pos()==87 and all(h.shape==(2,64,16) for h in cache.event_age_history.values())
        assert (torch.cat(chunks,dim=1)-full).norm()<.025*full.norm()
        first=new_cache(1)
        model(ids[:1,:71].contiguous(),kv_cache=first)
        cache.reset()
        assert not cache.event_age_history
        cache.prefill(first)
        prefixes=ids[:1,:71].expand(2,-1)
        joined=torch.cat((prefixes,ids[:,71:]),dim=1)
        got=model(ids[:,71:].contiguous(),kv_cache=cache)
        want=model(joined)[:,71:]
        assert (got-want).norm()<.025*want.norm() and first.get_pos()==71
        for mode in ('plain','uniform','reverse'):
            for b in model.blocks:
                b.event_age_mode=mode
            y=model(ids)
            assert not torch.equal(y,full)
            if mode=='plain':
                assert torch.equal(y,vanilla(ids))
        for b in model.blocks:
            b.event_age_mode='recent'
    value=model(ids, (ids+3)%256)
    value.backward()
    assert value.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.age_gains.grad.norm()>0 for b in model.blocks)
