from dataclasses import replace

import pytest
import torch

from nanochat.complementary_depth_writes import add_source, initial_state
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_explicit_pair_expectations_and_gradients(gpu):
    f=torch.randn(7,2,3,12,device='cuda',dtype=torch.float64,requires_grad=True)
    q=torch.rand(6,2,3,2,1,device='cuda',dtype=f.dtype,requires_grad=True)
    r=torch.randn_like(q,requires_grad=True)
    all_q=torch.cat((torch.ones_like(q[:1]),.25+q),dim=0)
    all_r=torch.cat((torch.zeros_like(r[:1]),r.tanh()),dim=0)
    for mode in ('complementary','quality','similar','plain'):
        state=initial_state(f[0],2)
        for n in range(2,8):
            state=add_source(state,f[n-1],all_q[n-1],all_r[n-1],n,mode)
            qi,ri=all_q[:n],all_r[:n]
            dif=(ri[:,None]-ri[None,:]).square()
            k=.25+dif if mode=='complementary' else 4.25-dif if mode=='similar' else torch.ones_like(dif)
            pairs=qi[:,None]*qi[None,:]*k if mode!='plain' else torch.ones_like(dif)
            values=f[:n].unflatten(-1,(2,6))
            target=(n*((values[:,None]+values[None,:])*.5*pairs).sum((0,1))/pairs.sum((0,1))).flatten(-2)
            torch.testing.assert_close(state[0],target)
        if mode=='complementary':
            v=torch.randn_like(target)
            def grads(z):
                return torch.autograd.grad((v*z).sum(),(f,q,r),retain_graph=True)
            for a,b in zip(grads(state[0]),grads(target)):
                torch.testing.assert_close(a,b)
    # Witness: two symmetric sources acquire unequal weights once a duplicate role arrives.
    role=torch.tensor([-1.,1.,1.],device='cuda')
    dm=.25+(role[:,None]-role[None,:]).square()
    assert dm[:2,:2].sum(1).unique().numel()==1 and dm.sum(1)[0]>dm.sum(1)[1]


def test_backbone_and_decoder(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=80,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,complementary_depth_writes=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,complementary_depth_writes=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    controls={id(b.depth_pair_controls) for b in model.blocks}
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
        assert set(missing)=={f'blocks.{i}.depth_pair_controls' for i in range(cfg.depth)} and not unexpected
        for b in model.blocks:
            b.depth_pair_controls[:,0].normal_(std=.25)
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
        for mode in ('plain','quality','similar'):
            for b in model.blocks:
                b.depth_pair_mode=mode
            got=model(ids)
            assert not torch.equal(full,got)
            if mode=='plain':
                assert torch.equal(got,vanilla(ids))
        for b in model.blocks:
            b.depth_pair_mode='complementary'
    loss=model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.depth_pair_controls.grad.norm()>0 for b in model.blocks)
