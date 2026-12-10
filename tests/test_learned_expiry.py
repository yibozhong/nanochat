from dataclasses import replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.learned_expiry import advance, initial, parts, read, readout, reference_schedule
from nanochat.learned_expiry_kernel import Schedule
from nanochat.writer_expiry import horizon_read, permanent_read, write
from test_momentum import gpu, make, inputs


def test_fractional_deposits_and_reverse_across_writers(gpu):
    # Includes exact knots, left/right fractions, deadlines outside the remaining depth,
    # and multiple writers targeting the same slot.
    sites, rows, width = 6, 7, 13
    medium = torch.randn(sites,rows,width,device='cuda',requires_grad=True)
    spans = torch.tensor([1.,1.2,2.3,3.99,4.,4.01,6.],device='cuda').repeat(sites,1).unsqueeze(-1).requires_grad_()
    def run(scatter):
        slots = tuple(torch.zeros(rows,width,device='cuda') for _ in range(sites))
        arrivals = []
        for m, life in zip(medium, spans):
            slots = scatter(m,life,slots)
            arrivals.append(slots[0])
            slots = slots[1:]
        return torch.stack(arrivals)
    fast = run(lambda m,l,q: Schedule.apply(m,l,*q))
    slow = run(reference_schedule)
    torch.testing.assert_close(fast,slow,atol=2e-6,rtol=2e-6)
    weights = torch.randn_like(fast)
    for a,b in zip(torch.autograd.grad((fast*weights).sum(),(medium,spans)),
                   torch.autograd.grad((slow*weights).sum(),(medium,spans))):
        torch.testing.assert_close(a,b,atol=5e-6,rtol=3e-5)
    # A single L=2.3 write appears on reads 1, 2 and 30% of read 3.
    unit = torch.ones(1,1,device='cuda')
    q = reference_schedule(unit,2.3*unit,tuple(torch.zeros_like(unit) for _ in range(4)))
    torch.testing.assert_close(1-torch.stack(q).cumsum(0).flatten(),unit.new_tensor([1.,.3,0.,0.]))


def test_four_init_reproduces_every_parent_read(gpu):
    rows,d,groups,sites = 13,64,4,10
    h=torch.randn(rows,d,device='cuda', dtype=torch.bfloat16)
    gains=torch.randn(2,d,device='cuda')
    c=torch.randn(groups,2,d//groups+1,device='cuda')
    zero=torch.zeros_like(h)
    state=initial(h,sites)
    parent=(h,zero,zero,zero,zero)
    for _ in range(sites):
        torch.testing.assert_close(read(*state[:3],gains).float(),horizon_read(parent,gains).float(),atol=.016,rtol=.008)
        update=torch.randn_like(h)
        short,m,l=parts(update,c,torch.zeros(d+1,device='cuda'),sites)
        assert torch.all(l==4)
        pending=reference_schedule(m,l,state[3])
        state=(*advance(*state[:3],update,short,m,pending[0]),pending[1:])
        parent=write(parent,update,c)
    torch.testing.assert_close(readout(state).float(),permanent_read(parent).float(),atol=.016,rtol=.008)


@pytest.mark.parametrize('mode',['layer','token'])
def test_model_causal_cache_gradients_and_optimizer(gpu,mode):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                         streams=1,writer_expiry=True,expiry_horizon_read=True,expiry_duration=mode)
    model=make(cfg)
    parent=make(replace(cfg,expiry_duration='fixed'))
    parent.load_state_dict({name:model.state_dict()[name] for name in parent.state_dict()})
    ids,labels=inputs()
    with torch.no_grad():
        full=model(ids)
        base=parent(ids)
        assert (full-base).norm() < .004*base.norm()
        model.duration_controls[:, -1].fill_(-.85)
        if mode=='token':
            model.duration_controls[:,:-1].normal_(std=.2)
        full=model(ids)
        other=ids.clone();other[:,8:]=(other[:,8:]+11)%256
        assert torch.equal(full[:,:8],model(other)[:,:8])
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        chunked=torch.cat([model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,7),(7,8),(8,16))],1)
        assert (full-chunked).norm() < .03*full.norm()
    opt,_=optimizer_for(model)
    group,=[g for g in opt.param_groups if any(p is model.duration_controls for p in g['params'])]
    assert group['kind']=='adamw' and group['weight_decay']==0
    model(ids,labels).backward()
    grad=model.duration_controls.grad
    assert grad.isfinite().all() and grad[:-4].norm()>0


@pytest.mark.parametrize('mode',['layer','token'])
def test_fused_write_reader_and_gradients(gpu,mode):
    from nanochat.learned_expiry_kernel import FusedDurationWrite
    torch.manual_seed(143)
    rows,width,groups,sites=19,128,4,6
    def variable(*shape,dtype=torch.float32):
        return torch.randn(*shape,device='cuda',dtype=dtype,requires_grad=True)
    h=variable(rows,width,dtype=torch.bfloat16)
    updates=variable(sites,rows,width,dtype=torch.bfloat16)
    expiry=variable(sites,groups,2,width//groups+1)
    clock=variable(sites,width+1 if mode=='token' else 1)
    gains=variable(sites-1,2,width)
    with torch.no_grad():
        clock[:,-1].copy_(clock.new_tensor([-3.,-1.7,0.,.92,2.,3.]))
    def run(fused):
        v,n,l,slots=initial(h,sites)
        queries=[]
        for i,u in enumerate(updates):
            gain=gains[i] if i+1<sites else None
            if fused:
                v,n,l,q,*slots=FusedDurationWrite.apply(v,n,l,u,expiry[i],clock[i],gain,sites,*slots)
            else:
                short,m,life=parts(u,expiry[i],clock[i],sites)
                slots=reference_schedule(m,life,slots)
                v,n,l=advance(v,n,l,u,short,m,slots[0])
                slots=slots[1:]
                q=read(v,n,l,gain) if gain is not None else readout((v,n,l,slots))
            queries.append(q)
        return torch.stack(queries)
    ref=run(False)
    out=run(True)
    torch.testing.assert_close(out.float(),ref.float(),atol=.032,rtol=.012)
    dy=torch.randn_like(ref)
    args=(h,updates,expiry,clock,gains)
    want=torch.autograd.grad((ref.float()*dy).sum(),args)
    got=torch.autograd.grad((out.float()*dy).sum(),args)
    for name,x,y in zip(('state','update','expiry','duration','read'),got,want):
        assert x.isfinite().all() and (x-y).float().norm() <= .018*y.float().norm().clamp_min(.02), name
