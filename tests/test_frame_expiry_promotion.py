import torch
from nanochat.connection_model import ConnectionConfig
from nanochat.frame_expiry_promotion import step,promoted
from nanochat.engine import KVCache
from test_momentum import gpu,make,inputs


def test_fixed_mass_and_credit_at_the_last_reader(gpu):
    dtype=torch.float32
    h,t,u=(torch.randn(3,8,device='cuda',dtype=dtype) for _ in range(3))
    z=torch.zeros_like(u);state=(h,t,z,z,z,z,z)
    controls=torch.tensor([0.,.1,-1.],device='cuda')
    expiry=torch.zeros(2,2,5,device='cuda')
    state=step(state,u,controls,expiry)
    msg=state[5].clone()
    for _ in range(3):
        assert state[-1].count_nonzero()==0
        state=step(state,z,controls,expiry)
    assert torch.equal(msg,state[-1])
    for evidence in (u,msg,-u):
        credit=promoted(msg,evidence)
        torch.testing.assert_close(credit.abs().sum(-1),.25*msg.abs().sum(-1))
        assert torch.all(credit*msg>=0)
    assert not torch.equal(promoted(msg,msg),promoted(msg,-u))
    old=state[0];state=step(state,z,controls,expiry)
    assert not torch.equal(old,state[0]) and state[-1].count_nonzero()==0


def test_fused_outputs_and_all_gradients(gpu):
    torch.manual_seed(832)
    rows,d,groups=37,128,4
    def variable(dtype,*shape):
        return torch.randn(*shape,device='cuda',dtype=dtype,requires_grad=True)
    state=tuple(variable(torch.bfloat16,rows,d) for _ in range(7))
    u=variable(torch.bfloat16,rows,d);ctrl=variable(torch.float32,3);exp=variable(torch.float32,groups,2,d//groups+1)
    xs=(*state,u,ctrl,exp)
    for inputs_ in (xs,(*state[:6],torch.zeros_like(state[6],requires_grad=True),u,ctrl,exp)):
        ref=step(inputs_[:7],*inputs_[7:])
        actual=step(inputs_[:7],*inputs_[7:],fused=True)
        grads=[torch.randn_like(y) for y in ref]
        for x,y in zip(ref,actual):
            torch.testing.assert_close(x.float(),y.float(),atol=.032,rtol=.018)
        def norm_grad(out):
            return torch.autograd.grad(sum((y.float()*g.float()).sum() for y,g in zip(out,grads)),
                                       inputs_,allow_unused=True)
        for x,y in zip(norm_grad(ref),norm_grad(actual)):
            if x is None:
                assert y is None
            else:
                assert torch.isfinite(y).all() and (x.float()-y.float()).norm() < .035*x.float().norm().clamp_min(.01)


def test_cache_and_causality(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,streams=1,
                         writer_expiry=True,expiry_horizon_read=True,frame_transport=True,frame_expiry_promotion=True)
    model=make(cfg)
    x,y=inputs()
    with torch.no_grad():
        full=model(x);other=x.clone();other[:,8:]=(other[:,8:]+11)%256
        assert torch.equal(model(other)[:,:8],full[:,:8])
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        out=torch.cat([model(x[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,8),(8,16))],1)
        assert (out-full).norm()<.03*full.norm()
    model(x,y).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in (model.expiry_controls,model.horizon_gains,model.frame_controls))
