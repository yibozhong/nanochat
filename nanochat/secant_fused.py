"""Fused grouped secant update with two full-width RMS retractions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms2(x, W: tl.constexpr):
    return tl.sum(tl.sum(x*x, 2), 1) / W + 1.e-12


@triton.jit
def _global(x, W: tl.constexpr):
    return (tl.sum(tl.sum(x, 2), 1) / W)[:, None, None]


@triton.jit
def _controls(P, g, c, G: tl.constexpr):
    weights = tl.load(P+g[:, None]*9+c[None, :], g[:, None]<G, 0.).to(tl.float32)
    bias = tl.load(P+g*9+8, g<G, 0.).to(tl.float32)
    return weights, bias


@triton.jit
def _forward_fields(H, V, A, F, P, Q, t, g, c, N: tl.constexpr, G: tl.constexpr, REVIEW: tl.constexpr):
    row = t[:, None]*G+g[None, :]
    valid = (t[:, None]<N) & (g[None, :]<G)
    addr = row[:, :, None]*8+c[None, None, :]
    h = tl.load(H+addr,valid[:, :, None],0.).to(tl.float32)
    f = tl.load(F+addr,valid[:, :, None],0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(f*f,2)*.125+.0025)
    p = f*inv[:, :, None]
    pw,pb = _controls(P,g,c,G)
    alpha = .5*tl.sigmoid(tl.sum(p*pw[None,:,:],2)*.3535533905932738+pb[None,:])
    if REVIEW:
        v = tl.load(V+addr,valid[:, :, None],0.).to(tl.float32)
        a = tl.load(A+row,valid,0.).to(tl.float32)+1.e-6
        qw,qb = _controls(Q,g,c,G)
        k = 4.*tl.sigmoid(tl.sum(p*qw[None,:,:],2)*.3535533905932738+qb[None,:])
        z = tl.maximum(-tl.sum(v*p,2)*.125,0.)
        den = a+k*z
        retain = a/den
        s = h+v*retain[:,:,None]
        scale = tl.sqrt(_rms2(h,8*G)/_rms2(s,8*G))
        hn = (s*scale[:,None,None]).to(H.dtype.element_ty).to(tl.float32)
        vv = tl.sum(v*v,2)*.125
        free = p+v*(z/tl.maximum(vv,1.e-8))[:,:,None]
    else:
        hn = h
        free = p
    vn = (free*alpha[:,:,None]).to(F.dtype.element_ty).to(tl.float32)
    return h,f,p,inv,alpha,hn,free,vn


@triton.jit
def _forward(H,V,A,F,P,Q,Y,HN,VN,AN,N:tl.constexpr,G:tl.constexpr,B:tl.constexpr,T:tl.constexpr,REVIEW:tl.constexpr):
    t = tl.program_id(0)*T+tl.arange(0,T)
    g,c = tl.arange(0,B),tl.arange(0,8)
    row = t[:,None]*G+g[None,:]
    valid = (t[:,None]<N) & (g[None,:]<G)
    addr = row[:,:,None]*8+c[None,None,:]
    h,f,p,inv,alpha,hn,free,vn = _forward_fields(H,V,A,F,P,Q,t,g,c,N,G,REVIEW)
    b = hn+vn
    factor = tl.sqrt(_rms2(hn,8*G)/_rms2(b,8*G))
    tl.store(Y+addr,b*factor[:,None,None],valid[:,:,None])
    tl.store(HN+addr,hn,valid[:,:,None])
    tl.store(VN+addr,vn,valid[:,:,None])
    tl.store(AN+row,tl.sum(free*vn,2)*.125,valid)


@triton.jit
def _param_grad(OUT, da, p, g, c, G:tl.constexpr):
    row = tl.program_id(0)*G+g
    tl.store(OUT+row[:,None]*9+c[None,:],tl.sum(da[:,:,None]*p,0)*.3535533905932738,g[:,None]<G)
    tl.store(OUT+row*9+8,tl.sum(da,0),g<G)


@triton.jit
def _backward(H,V,A,F,P,Q,DY,DHN,DVN,DAN,DH,DV,DA,DF,DP,DQ,N:tl.constexpr,G:tl.constexpr,B:tl.constexpr,T:tl.constexpr,REVIEW:tl.constexpr):
    t = tl.program_id(0)*T+tl.arange(0,T)
    g,c = tl.arange(0,B),tl.arange(0,8)
    row = t[:,None]*G+g[None,:]
    valid = (t[:,None]<N) & (g[None,:]<G)
    addr = row[:,:,None]*8+c[None,None,:]
    h,f,p,inv,alpha,hn,free,vn = _forward_fields(H,V,A,F,P,Q,t,g,c,N,G,REVIEW)
    dy = tl.load(DY+addr,valid[:,:,None],0.).to(tl.float32)
    dhn = tl.load(DHN+addr,valid[:,:,None],0.).to(tl.float32)
    dvn = tl.load(DVN+addr,valid[:,:,None],0.).to(tl.float32)
    dan = tl.load(DAN+row,valid,0.).to(tl.float32)
    b = hn+vn
    hn2, b2 = _rms2(hn,8*G), _rms2(b,8*G)
    s2 = tl.sqrt(hn2/b2)[:,None,None]
    radial = s2*_global(dy*b,8*G)
    db = s2*dy - b*radial/b2[:,None,None]
    dhn += (db+hn*radial/hn2[:,None,None]).to(H.dtype.element_ty).to(tl.float32)
    dvn += db.to(F.dtype.element_ty).to(tl.float32)+(dan[:,:,None]*free*.125).to(F.dtype.element_ty).to(tl.float32)
    dvn = dvn.to(F.dtype.element_ty).to(tl.float32)
    dfree = dan[:,:,None]*vn*.125+alpha[:,:,None]*dvn
    dlogit = tl.sum(dvn*free,2)*alpha*(1.-2.*alpha)
    pw,pb = _controls(P,g,c,G)
    _param_grad(DP,dlogit,p,g,c,G)
    dp = dfree+dlogit[:,:,None]*pw[None,:,:]*.3535533905932738
    if REVIEW:
        v = tl.load(V+addr,valid[:,:,None],0.).to(tl.float32)
        a = tl.load(A+row,valid,0.).to(tl.float32)+1.e-6
        qw,qb = _controls(Q,g,c,G)
        k = 4.*tl.sigmoid(tl.sum(p*qw[None,:,:],2)*.3535533905932738+qb[None,:])
        z = tl.maximum(-tl.sum(v*p,2)*.125,0.)
        vv = tl.sum(v*v,2)*.125
        safe = tl.maximum(vv,1.e-8)
        dz = tl.sum(dfree*v,2)/safe
        dv = dfree*(z/safe)[:,:,None] - v*(tl.where(vv>=1.e-8,.25*dz*z/safe,0.))[:,:,None]
        den = a+k*z
        retain = a/den
        s = h+v*retain[:,:,None]
        h2, s1sq = _rms2(h,8*G),_rms2(s,8*G)
        s1 = tl.sqrt(h2/s1sq)[:,None,None]
        dhn = dhn.to(H.dtype.element_ty).to(tl.float32)
        radial1 = s1*_global(dhn*s,8*G)
        ds = s1*dhn - s*radial1/s1sq[:,None,None]
        dh = ds+h*radial1/h2[:,None,None]
        dr = tl.sum(ds*v,2)
        da = dr*k*z/(den*den)
        dklogit = -dr*retain*z/den * k*(1.-.25*k)
        dz = tl.where(z>0., (dz-dr*retain*k/den)*.125,0.)
        dp += dklogit[:,:,None]*qw[None,:,:]*.3535533905932738 - v*dz[:,:,None]
        dv += ds*retain[:,:,None]-p*dz[:,:,None]
        _param_grad(DQ,dklogit,p,g,c,G)
        tl.store(DV+addr,dv,valid[:,:,None])
        tl.store(DA+row,da,valid)
    else:
        dh = dhn
    df = inv[:,:,None]*(dp-p*(tl.sum(dp*p,2)*.125)[:,:,None])
    tl.store(DH+addr,dh,valid[:,:,None])
    tl.store(DF+addr,df,valid[:,:,None])


class SecantUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, a, force, proposal, review):
        force = force.contiguous()
        has_review = review is not None
        q = review if has_review else proposal
        groups = proposal.size(0)
        tokens = h.numel()//(8*groups)
        out = (torch.empty_like(force),torch.empty_like(h),torch.empty_like(force),torch.empty_like(a))
        _forward[(triton.cdiv(tokens,4),)](h,v,a,force,proposal,q,*out,tokens,groups,triton.next_power_of_2(groups),4,has_review,enable_fp_fusion=False)
        ctx.save_for_backward(h,v,a,force,proposal,q)
        ctx.has_review = has_review
        return out

    @staticmethod
    def backward(ctx, dy, dhn, dvn, dan):
        h,v,a,force,proposal,q = ctx.saved_tensors
        groups = proposal.size(0)
        tokens = h.numel()//(8*groups)
        tiles = triton.cdiv(tokens,4)
        dh,df = torch.empty_like(h),torch.empty_like(force)
        dv = torch.empty_like(v) if ctx.has_review else v
        da = torch.empty_like(a) if ctx.has_review else a
        dp = proposal.new_empty((tiles,*proposal.shape))
        dq = torch.empty_like(dp) if ctx.has_review else dp
        _backward[(tiles,)](h,v,a,force,proposal,q,dy.contiguous(),dhn.contiguous(),dvn.contiguous(),dan.contiguous(),
                            dh,dv,da,df,dp,dq,tokens,groups,triton.next_power_of_2(groups),4,ctx.has_review,enable_fp_fusion=False)
        return dh,(dv if ctx.has_review else None),(da if ctx.has_review else None),df,dp.sum(0),(dq.sum(0) if ctx.has_review else None)
