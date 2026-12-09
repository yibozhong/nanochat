"""Fused per-group residual admission and gradients."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fields(T,U,F,D,C,t,g,c,N:tl.constexpr,G:tl.constexpr):
    row = t[:,None]*G+g[None,:]
    valid = (t[:,None]<N) & (g[None,:]<G)
    off = row[:,:,None]*8+c[None,None,:]
    old = tl.load(T+off,valid[:,:,None],0.).to(tl.float32)
    new = tl.load(F+off,valid[:,:,None],0.).to(tl.float32)
    u = tl.load(U+off,valid[:,:,None],0.).to(tl.float32) + new
    total = (old+new).to(T.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(tl.sum(total*total,2)*.125 + 1.e-6)
    z = total*inv[:,:,None]
    vec = g[:,None]*16+c[None,:]
    shift = tl.load(D+vec,g[:,None]<G,0.).to(tl.float32)
    gain = tl.load(D+vec+8,g[:,None]<G,0.).to(tl.float32)
    q = shift[None,:,:]+gain[None,:,:]*z
    gatevec = g[:,None]*18+c[None,:]
    v_keep = tl.load(C+gatevec,g[:,None]<G,0.).to(tl.float32)
    v_read = tl.load(C+gatevec+9,g[:,None]<G,0.).to(tl.float32)
    b_keep = tl.load(C+g*18+8,g<G,0.).to(tl.float32)
    b_read = tl.load(C+g*18+17,g<G,0.).to(tl.float32)
    keep = tl.sigmoid(b_keep[None,:]+.3535533905932738*tl.sum(z*v_keep[None,:,:],2))
    raw_read = b_read[None,:]+.3535533905932738*tl.sum(z*v_read[None,:,:],2)
    beta = 2.*tl.sigmoid(2.*raw_read)-1.
    scale = 1./(tl.sum(q*q,2)*.125+.0025)
    a = tl.sum(q*u,2)*.125*scale
    unseen = u-a[:,:,None]*q
    pending = (unseen*keep[:,:,None]).to(T.dtype.element_ty).to(tl.float32)
    return total,z,inv,u,q,gain,scale,a,keep,beta,v_keep,v_read,unseen,pending


@triton.jit
def _forward(T,U,F,D,C,READ,TOTAL,OUT,N:tl.constexpr,G:tl.constexpr,B:tl.constexpr,R:tl.constexpr):
    t = tl.program_id(1)*R+tl.arange(0,R)
    g,c = tl.program_id(0)*B+tl.arange(0,B),tl.arange(0,8)
    row=t[:,None]*G+g[None,:]
    off=row[:,:,None]*8+c[None,None,:]
    mask=(t[:,None]<N)&(g[None,:]<G)
    total,z,inv,u,q,gain,scale,a,keep,beta,v_keep,v_read,unseen,pending = _fields(T,U,F,D,C,t,g,c,N,G)
    tl.store(TOTAL+off,total,mask[:,:,None])
    tl.store(OUT+off,pending,mask[:,:,None])
    tl.store(READ+off,total+beta[:,:,None]*pending,mask[:,:,None])


@triton.jit
def _backward(T,U,F,D,C,DR,DT,DU,GT,GU,GF,GD,GC,N:tl.constexpr,G:tl.constexpr,B:tl.constexpr,R:tl.constexpr):
    t = tl.program_id(1)*R+tl.arange(0,R)
    g,c = tl.program_id(0)*B+tl.arange(0,B),tl.arange(0,8)
    row=t[:,None]*G+g[None,:]
    off=row[:,:,None]*8+c[None,None,:]
    mask=(t[:,None]<N)&(g[None,:]<G)
    total,z,inv,u,q,gain,scale,a,keep,beta,v_keep,v_read,unseen,pending = _fields(T,U,F,D,C,t,g,c,N,G)
    dr=tl.load(DR+off,mask[:,:,None],0.).to(tl.float32)
    dt=tl.load(DT+off,mask[:,:,None],0.).to(tl.float32)
    du=tl.load(DU+off,mask[:,:,None],0.).to(tl.float32)
    dbeta=tl.sum(dr*pending,2)*(1.-beta*beta)
    dn=(du+(dr*beta[:,:,None]).to(T.dtype.element_ty).to(tl.float32)).to(T.dtype.element_ty).to(tl.float32)
    dk=tl.sum(dn*unseen,2)*keep*(1.-keep)
    dl=dn*keep[:,:,None]
    da=-tl.sum(dl*q,2)*.125*scale
    gu=dl+da[:,:,None]*q
    gq=-dl*a[:,:,None]+da[:,:,None]*(u-2.*a[:,:,None]*q)
    dz=gq*gain[None,:,:]+.3535533905932738*(dk[:,:,None]*v_keep[None,:,:]+dbeta[:,:,None]*v_read[None,:,:])
    dtotal=inv[:,:,None]*(dz-z*(tl.sum(dz*z,2)*.125)[:,:,None])
    gtotal=(dt+(dr+dtotal).to(T.dtype.element_ty).to(tl.float32)).to(T.dtype.element_ty).to(tl.float32)
    tl.store(GT+off,gtotal,mask[:,:,None])
    tl.store(GU+off,gu,mask[:,:,None])
    tl.store(GF+off,gtotal+gu.to(F.dtype.element_ty).to(tl.float32),mask[:,:,None])
    group=tl.program_id(1)*G+g
    vd=group[:,None]*16+c[None,:]
    vc=group[:,None]*18+c[None,:]
    tl.store(GD+vd,tl.sum(gq,0),g[:,None]<G)
    tl.store(GD+vd+8,tl.sum(gq*z,0),g[:,None]<G)
    tl.store(GC+vc,.3535533905932738*tl.sum(dk[:,:,None]*z,0),g[:,None]<G)
    tl.store(GC+vc+9,.3535533905932738*tl.sum(dbeta[:,:,None]*z,0),g[:,None]<G)
    tl.store(GC+group*18+8,tl.sum(dk,0),g<G)
    tl.store(GC+group*18+17,tl.sum(dbeta,0),g<G)


class Admission(torch.autograd.Function):
    @staticmethod
    def forward(ctx, total, pending, update, direction, gates):
        update = update.contiguous()
        groups = direction.size(0)
        n = total.numel()//(8*groups)
        outputs = tuple(torch.empty_like(total) for _ in range(3))
        grid = (triton.cdiv(groups,16),triton.cdiv(n,8))
        _forward[grid](total,pending,update,direction,gates,*outputs,n,groups,16,8,enable_fp_fusion=False)
        ctx.save_for_backward(total,pending,update,direction,gates)
        return outputs

    @staticmethod
    def backward(ctx, dr, dt, du):
        total,pending,update,direction,gates = ctx.saved_tensors
        groups = direction.size(0)
        n = total.numel()//(8*groups)
        tiles = triton.cdiv(n,8)
        grads = tuple(torch.empty_like(x) for x in (total,pending,update))
        gd = direction.new_empty((tiles,*direction.shape))
        gc = gates.new_empty((tiles,*gates.shape))
        _backward[(triton.cdiv(groups,16),tiles)](total,pending,update,direction,gates,dr.contiguous(),
                        dt.contiguous(),du.contiguous(),*grads,gd,gc,n,groups,16,8,enable_fp_fusion=False)
        return (*grads, gd.sum(0), gc.sum(0))
