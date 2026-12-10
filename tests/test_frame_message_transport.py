import torch
from dataclasses import replace
from nanochat.connection_model import ConnectionConfig
from nanochat.frame_message_transport import transport,step
from nanochat.frame_write_expiry import write
from nanochat.engine import KVCache
from test_momentum import gpu,make,inputs


def test_fractional_rotation_dense_reference_and_inverse(gpu):
    import math
    d=12
    h,t,u,m=(torch.randn(4,d,device='cuda',requires_grad=True) for _ in range(4))
    control=torch.randn(3,device='cuda',requires_grad=True)
    expiry=torch.randn(2,2,d//2+1,device='cuda',requires_grad=True)
    p=control[1].cos()*h+control[1].sin()*t
    x=u.unflatten(-1,(2,-1))
    normalized=x/((.25+x.square().mean(-1,keepdim=True))*x.shape[-1]).sqrt()
    logits=torch.einsum('ngc,gjc->ngj',normalized,expiry[...,:-1])+expiry[...,-1]
    s,b=logits.sigmoid().unbind(-1)
    z=((1-s)*(1-b))[...,None]*x
    z=z.flatten(-2)*control[2].sigmoid()/(.0025+u.square().mean(-1,keepdim=True)).sqrt()
    # Matrix logarithm is unnecessary. Diagonalize i*A (Hermitian) to evaluate the fractional map.
    a=(z.unsqueeze(-1)*p.unsqueeze(-2)-p.unsqueeze(-1)*z.unsqueeze(-2)).double()/d
    val,vec=torch.linalg.eigh(1j*a)
    phase=torch.exp(-2j*.25*val.atan())
    mat=(vec*phase.unsqueeze(-2))@vec.mH
    truth=(mat.real@m.double().unsqueeze(-1)).squeeze(-1)
    out,=transport((m,),h,t,u,control,expiry,.25)
    torch.testing.assert_close(out.double(),truth,atol=2e-6,rtol=2e-5)
    back,=transport((out,),h,t,u,control,expiry,-.25)
    torch.testing.assert_close(back,m,atol=2e-6,rtol=2e-5)
    variables=(h,t,u,m,control,expiry)
    cot=torch.randn_like(out)
    grads=torch.autograd.grad((out*cot).sum(),variables)
    for v,g in zip(variables,grads):
        direction=torch.randn_like(v)
        def value(eps):
            args=[w+eps*direction if w is v else w for w in variables]
            h1,t1,u1,m1,c1,w1=args
            return (transport((m1,),h1,t1,u1,c1,w1,.25)[0]*cot).sum()
        torch.testing.assert_close((g*direction).sum(),(value(.002)-value(-.002))/.004,rtol=.02,atol=.003)


def test_queue_birth_and_exact_zero_control(gpu):
    state=tuple(torch.randn(3,8,device='cuda') for _ in range(6))
    u=torch.randn_like(state[0]);f=torch.randn(3,device='cuda');w=torch.randn(2,2,5,device='cuda')
    base=write(state,u,f,w);zero=step(state,u,f,w,0)
    assert all(torch.equal(a,b) for a,b in zip(base,zero))
    changed=step(state,u,f,w,.25)
    assert all(torch.equal(base[i],changed[i]) for i in (0,1,5))
    assert not torch.equal(base[2],changed[2])


def test_cache_causality_and_gradients(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=32,vocab_size=256,streams=1,
                         writer_expiry=True,expiry_horizon_read=True,frame_transport=True,frame_message_transport=True)
    model=make(cfg);x,y=inputs()
    with torch.no_grad():
        full=model(x);other=x.clone();other[:,8:]=(other[:,8:]+1)%256
        assert torch.equal(full[:,:8],model(other)[:,:8])
        cache=KVCache(2,2,32,64,3,'cuda',torch.bfloat16)
        chunks=torch.cat([model(x[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,7),(7,8),(8,16))],1)
        assert (chunks-full).norm()<.03*full.norm()
    model(x,y).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in (model.expiry_controls,model.frame_controls,model.horizon_gains))
