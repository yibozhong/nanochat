"""Fused Cayley rotation and finite-lifetime writes for contiguous BF16 state."""
import torch
import triton
import triton.language as tl


@triton.jit
def _dot(x, y, D: tl.constexpr):
    return tl.sum(x*y, 1)[:, None] / D


@triton.jit
def _row(X, offsets, mask):
    return tl.load(X + offsets, mask, other=0.).to(tl.float32)


@triton.jit
def _gates(U, W, T: tl.constexpr, G: tl.constexpr, C: tl.constexpr):
    channel = tl.arange(0, G*C)
    g = channel // C
    off = 2*g*(C+1) + channel % C
    groups = tl.arange(0,G)
    w0 = tl.load(W+off)
    w1 = tl.load(W+off+C+1)
    u = tl.reshape(U,(T,G,C))
    inv = tl.rsqrt(.25 + tl.sum(u*u,2)/C)
    factor = inv * (1./tl.sqrt(C*1.))
    logit0 = tl.sum(tl.reshape(U*w0[None,:],(T,G,C)),2)*factor + tl.load(W+2*groups*(C+1)+C)[None,:]
    logit1 = tl.sum(tl.reshape(U*w1[None,:],(T,G,C)),2)*factor + tl.load(W+2*groups*(C+1)+2*C+1)[None,:]
    return tl.sigmoid(logit0), tl.sigmoid(logit1), inv


@triton.jit
def _bcast(x, T: tl.constexpr, G: tl.constexpr, C: tl.constexpr):
    return tl.reshape(tl.broadcast_to(x[:,:,None], (T,G,C)),(T,G*C))


@triton.jit
def _cayley(x, p, z, pp, pz, zz, factor, D: tl.constexpr, SIGN: tl.constexpr):
    px, zx = _dot(p,x,D), _dot(z,x,D)
    along_z = factor*(SIGN*px + pz*px - pp*zx)
    along_p = factor*(-SIGN*zx + pz*zx - zz*px)
    return x + along_z*z + along_p*p


@triton.jit
def _rotation(a,b,u,perm,K,D:tl.constexpr,credit=0.,PROMOTE:tl.constexpr=False):
    phi = tl.load(K+1)
    co, si = tl.cos(phi), tl.sin(phi)
    step = tl.sigmoid(tl.load(K+2))
    p = co*a + si*b
    inv = tl.rsqrt(.0025 + _dot(u,u,D))
    if PROMOTE:
        z = (u*perm + credit)*(step*inv)
    else:
        z = u*(perm*(step*inv))
    pp, pz, zz = _dot(p,p,D),_dot(p,z,D),_dot(z,z,D)
    factor = 2./(1.+tl.maximum(pp*zz-pz*pz,0.))
    return p,z,pp,pz,zz,factor,co,si,step,inv


@triton.jit
def _promotion(m,u,D:tl.constexpr):
    score = 1. + .5*u/(.05+tl.abs(u))
    mass = tl.abs(m)
    a = tl.sum(mass,1)[:,None]/D
    b = _dot(mass,score,D)
    denom = tl.where(b>0.,b,1.)
    ratio = .25*tl.where(b>0.,a/denom,1.)
    return m*score*ratio,score,denom,ratio


@triton.jit
def _forward(H,B,U,Due,K,W,Y,V,Near,Last,N:tl.constexpr,G:tl.constexpr,C:tl.constexpr,T:tl.constexpr,Mature=None,PROMOTE:tl.constexpr=False):
    rows = tl.program_id(0)*T + tl.arange(0,T)
    offsets = rows[:,None]*(G*C) + tl.arange(0,G*C)[None,:]
    mask = rows[:,None]<N
    a,b,u = _row(H,offsets,mask),_row(B,offsets,mask),_row(U,offsets,mask)
    short,cond,_ = _gates(u,W,T,G,C)
    permanent = _bcast((1-short)*(1-cond),T,G,C)
    credit = 0.
    if PROMOTE:
        credit,_,_,_ = _promotion(_row(Mature,offsets,mask),u,G*C)
    p,z,pp,pz,zz,factor,_,_,_,_ = _rotation(a,b,u,permanent,K,G*C,credit,PROMOTE)
    tl.store(Y+offsets,_cayley(a,p,z,pp,pz,zz,factor,G*C,1),mask)
    tl.store(V+offsets,_cayley(b,p,z,pp,pz,zz,factor,G*C,1),mask)
    tl.store(Near+offsets,_row(Due,offsets,mask)+_bcast(short,T,G,C)*u,mask)
    tl.store(Last+offsets,_bcast((1-short)*cond,T,G,C)*u,mask)


@triton.jit
def _axis_vjp(x, grad, p,z,pp,pz,zz,factor,D:tl.constexpr):
    # For y=R*x, (I+A)^(-1) grad = (grad+R^T grad)/2.
    gx = _cayley(grad,p,z,pp,pz,zz,factor,D,-1)
    adjoint = .5*(grad+gx)
    chord = x+_cayley(x,p,z,pp,pz,zz,factor,D,1)
    gz = adjoint*_dot(p,chord,D) - chord*_dot(p,adjoint,D)
    gp = chord*_dot(z,adjoint,D) - adjoint*_dot(z,chord,D)
    return gx,gp,gz


@triton.jit
def _backward(H,B,U,K,W,GY,GV,GN,GL,DH,DB,DU,DK,DW,N:tl.constexpr,G:tl.constexpr,C:tl.constexpr,T:tl.constexpr,Mature=None,DM=None,PROMOTE:tl.constexpr=False):
    block = tl.program_id(0)
    rows = block*T + tl.arange(0,T)
    channels = tl.arange(0,G*C)
    offsets = rows[:,None]*(G*C) + channels[None,:]
    mask = rows[:,None]<N
    a,b,u = _row(H,offsets,mask),_row(B,offsets,mask),_row(U,offsets,mask)
    s,q,inv_gate = _gates(u,W,T,G,C)
    short,medium = _bcast(s,T,G,C), _bcast((1-s)*q,T,G,C)
    perm = _bcast((1-s)*(1-q),T,G,C)
    credit = 0.
    if PROMOTE:
        m = _row(Mature,offsets,mask)
        credit,score,denom,ratio = _promotion(m,u,G*C)
    p,z,pp,pz,zz,factor,co,si,step,inv = _rotation(a,b,u,perm,K,G*C,credit,PROMOTE)
    ha,pa,za = _axis_vjp(a,_row(GY,offsets,mask),p,z,pp,pz,zz,factor,G*C)
    hb,pb,zb = _axis_vjp(b,_row(GV,offsets,mask),p,z,pp,pz,zz,factor,G*C)
    gp,gz = pa+pb,za+zb
    tl.store(DH+offsets,ha+gp*co,mask)
    tl.store(DB+offsets,hb+gp*si,mask)
    angle = tl.sum(tl.sum(gp*(-si*a+co*b),1),0)
    normalized = _dot(gz,z,G*C)
    dstep = tl.sum(tl.sum(normalized,1),0)*(G*C)*(1.-step)
    tl.store(DK+block*3,0.)
    tl.store(DK+block*3+1,angle)
    tl.store(DK+block*3+2,dstep)

    gs,gm = _row(GN,offsets,mask),_row(GL,offsets,mask)
    glong = gz*(step*inv)
    # Differentiate the 1 / 4 / permanent partition and the grouped RMS gates.
    ds = tl.sum(tl.reshape(u*(gs-glong),(T,G,C)),2)
    dm = tl.sum(tl.reshape(u*(gm-glong),(T,G,C)),2)
    ds = (ds-q*dm)*s*(1.-s)
    dq = dm*(1.-s)*q*(1.-q)
    woff = 2*(channels//C)*(C+1)+channels%C
    scale = inv_gate*(1./tl.sqrt(C*1.))
    gs0,gs1 = _bcast(ds*scale,T,G,C),_bcast(dq*scale,T,G,C)
    seed = gs0*tl.load(W+woff)[None,:] + gs1*tl.load(W+woff+C+1)[None,:]
    radial = tl.sum(tl.reshape(u*seed,(T,G,C)),2)*(inv_gate*inv_gate/C)
    du = short*gs + medium*gm + perm*glong - normalized*(inv*inv)*u + seed-u*_bcast(radial,T,G,C)
    if PROMOTE:
        # L1 normalization is per token. Dot uses a mean, matching the forward denominator.
        g = _dot(glong,m*score,G*C)/denom
        sign = tl.where(m>0.,1.,tl.where(m<0.,-1.,0.))
        dm = ratio*glong*score + sign*(.25-ratio*score)*g
        dscore = ratio*(glong*m - tl.abs(m)*g)
        du += dscore*.025/((.05+tl.abs(u))*(.05+tl.abs(u)))
        tl.store(DM+offsets,dm,mask)
    tl.store(DU+offsets,du,mask)
    slot = DW+block*2*G*(C+1)
    tl.store(slot+woff,tl.sum(u*gs0,0))
    tl.store(slot+woff+C+1,tl.sum(u*gs1,0))
    biases = tl.arange(0,G)*2*(C+1)+C
    tl.store(slot+biases,tl.sum(ds,0))
    tl.store(slot+biases+C+1,tl.sum(dq,0))


class FrameExpiryWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,t,u,due,control,expiry):
        h,t,u,due,control,expiry = [x.contiguous() for x in (h,t,u,due,control,expiry)]
        rows = h.numel()//h.size(-1)
        groups = expiry.size(0)
        width = h.size(-1)//groups
        tile = 1
        out = tuple(torch.empty_like(h) for _ in range(4))
        _forward[(triton.cdiv(rows,tile),)](h,t,u,due,control,expiry,*out,rows,groups,width,tile,num_warps=1)
        ctx.save_for_backward(h,t,u,control,expiry)
        return out

    @staticmethod
    def backward(ctx,gh,gt,gn,gl):
        h,t,u,control,expiry = ctx.saved_tensors
        rows,groups = h.numel()//h.size(-1),expiry.size(0)
        width = h.size(-1)//groups
        tile = 2
        blocks = triton.cdiv(rows,tile)
        dh,dt,du = (torch.empty_like(h) for _ in range(3))
        dk = control.new_empty((blocks,*control.shape))
        dw = expiry.new_empty((blocks,*expiry.shape))
        _backward[(blocks,)](h,t,u,control,expiry,gh.contiguous(),gt.contiguous(),gn.contiguous(),gl.contiguous(),
                             dh,dt,du,dk,dw,rows,groups,width,tile,num_warps=1)
        return dh,dt,du,gn,dk.sum(0),dw.sum(0)


class PromotedFrameWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,t,u,due,control,expiry,mature):
        h,t,u,due,control,expiry,mature = [x.contiguous() for x in (h,t,u,due,control,expiry,mature)]
        rows,groups = h.numel()//h.size(-1),expiry.size(0)
        width = h.size(-1)//groups
        out = tuple(torch.empty_like(h) for _ in range(4))
        _forward[(rows,)](h,t,u,due,control,expiry,*out,rows,groups,width,1,mature,True,num_warps=1)
        ctx.save_for_backward(h,t,u,control,expiry,mature)
        return out

    @staticmethod
    def backward(ctx,gh,gt,gn,gl):
        h,t,u,control,expiry,mature = ctx.saved_tensors
        rows,groups = h.numel()//h.size(-1),expiry.size(0)
        width = h.size(-1)//groups
        tile = 2
        blocks = triton.cdiv(rows,tile)
        dh,dt,du,dm = (torch.empty_like(h) for _ in range(4))
        dk = control.new_empty((blocks,*control.shape))
        dw = expiry.new_empty((blocks,*expiry.shape))
        _backward[(blocks,)](h,t,u,control,expiry,gh.contiguous(),gt.contiguous(),gn.contiguous(),gl.contiguous(),
                             dh,dt,du,dk,dw,rows,groups,width,tile,mature,dm,True,num_warps=1)
        return dh,dt,du,gn,dk.sum(0),dw.sum(0),dm


@triton.jit
def _temporary_input(a,b,n,later,co,si,gn,gl,D:tl.constexpr):
    # The pre-norm reader has a BF16 boundary matching frame_write_expiry.read.
    value = (a*co + b*si + n*gn + later*gl).to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(_dot(value,value,D)+1.1920928955078125e-7)
    return value,inv


@triton.jit
def _read_kernel(H,B,N,Q2,Q3,Q4,K,G,Y,DY,DH,DB,DN,DL,DK,DG,
                 ROWS:tl.constexpr,D:tl.constexpr,T:tl.constexpr,BACKWARD:tl.constexpr):
    tile = tl.program_id(0)
    rows = tile*T + tl.arange(0,T)
    channels = tl.arange(0,D)
    ix = rows[:,None]*D + channels[None,:]
    valid = rows[:,None]<ROWS
    a,b,n = _row(H,ix,valid),_row(B,ix,valid),_row(N,ix,valid)
    later = _row(Q2,ix,valid) + _row(Q3,ix,valid) + _row(Q4,ix,valid)
    phi = tl.load(K)
    co,si = tl.cos(phi),tl.sin(phi)
    gn = 2*tl.sigmoid(2*tl.load(G+channels))-1
    gl = 2*tl.sigmoid(2*tl.load(G+D+channels))-1
    v, inv = _temporary_input(a,b,n,later,co,si,1+2*gn[None,:],1+2*gl[None,:],D)
    if BACKWARD:
        dy = _row(DY,ix,valid)
        dv = ((dy - v*_dot(dy,v,D)*inv*inv)*inv).to(tl.bfloat16).to(tl.float32)
        tl.store(DH+ix,dv*co,valid)
        tl.store(DB+ix,dv*si,valid)
        tl.store(DN+ix,dv*(1+2*gn[None,:]),valid)
        tl.store(DL+ix,dv*(1+2*gl[None,:]),valid)
        tl.store(DK+tile,tl.sum(tl.sum(dv*(-si*a+co*b),1),0))
        tl.store(DG+tile*2*D+channels,tl.sum(dv*n,0)*2*(1-gn*gn))
        tl.store(DG+tile*2*D+D+channels,tl.sum(dv*later,0)*2*(1-gl*gl))
    else:
        tl.store(Y+ix,v*inv,valid)


class FrameExpiryNormalizedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,t,near,q2,q3,q4,control,gains):
        args=tuple(x.contiguous() for x in (h,t,near,q2,q3,q4,control,gains))
        width=h.size(-1)
        rows=h.numel()//width
        out=torch.empty_like(h)
        _read_kernel[(triton.cdiv(rows,4),)](*args,out,out,out,out,out,out,out,out,rows,width,4,False,num_warps=4)
        ctx.save_for_backward(*args)
        return out

    @staticmethod
    def backward(ctx,dy):
        args=ctx.saved_tensors
        h=args[0]
        width=h.size(-1)
        rows=h.numel()//width
        blocks=triton.cdiv(rows,4)
        da,db,dn,dl=(torch.empty_like(h) for _ in range(4))
        dk=args[-2].new_empty(blocks)
        dg=args[-1].new_empty((blocks,2,width))
        _read_kernel[(blocks,)](*args,h,dy.contiguous(),da,db,dn,dl,dk,dg,rows,width,4,True,num_warps=4)
        zero=dk.new_zeros(())
        return da,db,dn,dl,dl,dl,torch.stack((dk.sum(),zero,zero)),dg.sum(0)
