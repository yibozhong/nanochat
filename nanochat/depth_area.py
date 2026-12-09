"""Read the ordered area swept by residual writes in four-channel feature groups."""

import torch
import triton
import triton.language as tl


def initial_state(x):
    grouped = x.unflatten(-1, (-1, 4))
    area = x.new_zeros((6, *grouped.shape[:-1]))
    energy = grouped.float().square().mean(-1, keepdim=True)
    return x, x, area, energy


@triton.jit
def _four(X, row, valid):
    col = tl.arange(0,4)
    values = tl.load(X+4*tl.expand_dims(row,-1)+col,tl.expand_dims(valid,-1),0.).to(tl.float32)
    even,odd = tl.split(tl.reshape(values,row.shape+(2,2)))
    a,c = tl.split(even)
    b,d = tl.split(odd)
    return a,b,c,d


@triton.jit
def _store_four(X,row,a,b,c,d,valid):
    flat = tl.reshape(tl.join(tl.join(a,c),tl.join(b,d)),row.shape+(4,))
    tl.store(X+4*tl.expand_dims(row,-1)+tl.arange(0,4),flat,tl.expand_dims(valid,-1))


@triton.jit
def _skew(a,b,c,d,e,f,x,y,z,w):
    # Six lower-triangular entries in row-pair order 01,02,03,12,13,23.
    return -a*y-b*z-c*w, a*x-d*z-e*w, b*x+d*y-f*w, c*x+e*y+f*z


@triton.jit
def _append(OLD,NEW,row,valid,delta,K:tl.constexpr,STRIDE:tl.constexpr):
    value = (tl.load(OLD+row+K*STRIDE,valid,0.).to(tl.float32)+0.5*delta).to(NEW.dtype.element_ty)
    tl.store(NEW+row+K*STRIDE,value,valid)
    return value.to(tl.float32)


@triton.jit
def _area_fwd(P,A,E,U,Q,READ,NP,NA,NE,N:tl.constexpr,G:tl.constexpr,T:tl.constexpr,B:tl.constexpr):
    group = tl.program_id(0)*B+tl.arange(0,B)
    token = tl.program_id(1)*T+tl.arange(0,T)
    row = token[:,None]*G+group[None,:]
    valid = (token[:,None]<N) & (group[None,:]<G)
    h0,h1,h2,h3 = _four(P,row,valid)
    u0,u1,u2,u3 = _four(U,row,valid)
    a = _append(A,NA,row,valid,h0*u1-h1*u0,0,N*G)
    b = _append(A,NA,row,valid,h0*u2-h2*u0,1,N*G)
    c = _append(A,NA,row,valid,h0*u3-h3*u0,2,N*G)
    d = _append(A,NA,row,valid,h1*u2-h2*u1,3,N*G)
    e = _append(A,NA,row,valid,h1*u3-h3*u1,4,N*G)
    f = _append(A,NA,row,valid,h2*u3-h3*u2,5,N*G)
    x = (h0+u0).to(P.dtype.element_ty).to(tl.float32)
    y = (h1+u1).to(P.dtype.element_ty).to(tl.float32)
    z = (h2+u2).to(P.dtype.element_ty).to(tl.float32)
    w = (h3+u3).to(P.dtype.element_ty).to(tl.float32)
    _store_four(NP,row,x,y,z,w,valid)
    energy = tl.load(E+row,valid,0.)+.25*(u0*u0+u1*u1+u2*u2+u3*u3)
    tl.store(NE+row,energy,valid)
    scale = .5*tl.rsqrt(energy+.0025)
    inv = tl.rsqrt(.25*(x*x+y*y+z*z+w*w)+.0025)
    b0,b1,b2,b3 = _four(Q,group,group<G)
    g0,g1,g2,g3 = _four(Q+4*G,group,group<G)
    t0,t1,t2,t3 = _skew(a,b,c,d,e,f,b0+g0*x*inv,b1+g1*y*inv,b2+g2*z*inv,b3+g3*w*inv)
    _store_four(READ,row,x+scale*t0,y+scale*t1,z+scale*t2,w+scale*t3,valid)


@triton.jit
def _area_vjp(A,DA,OUT,row,valid,extra,K:tl.constexpr,STRIDE:tl.constexpr):
    stored = tl.load(A+row+K*STRIDE,valid,0.).to(tl.float32)
    grad = tl.load(DA+row+K*STRIDE,valid,0.).to(tl.float32)+extra
    tl.store(OUT+row+K*STRIDE,grad,valid)
    return stored,grad


@triton.jit
def _area_bwd(P,U,NA,NE,Q,DR,DP,DA,DE,OP,OU,OA,OE,OQ,N:tl.constexpr,G:tl.constexpr,T:tl.constexpr,B:tl.constexpr):
    group = tl.program_id(0)*B+tl.arange(0,B)
    token = tl.program_id(1)*T+tl.arange(0,T)
    row = token[:,None]*G+group[None,:]
    valid = (token[:,None]<N) & (group[None,:]<G)
    h0,h1,h2,h3 = _four(P,row,valid)
    u0,u1,u2,u3 = _four(U,row,valid)
    x = (h0+u0).to(P.dtype.element_ty).to(tl.float32)
    y = (h1+u1).to(P.dtype.element_ty).to(tl.float32)
    z = (h2+u2).to(P.dtype.element_ty).to(tl.float32)
    w = (h3+u3).to(P.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(.25*(x*x+y*y+z*z+w*w)+.0025)
    einv = tl.rsqrt(tl.load(NE+row,valid,0.)+.0025)
    scale = .5*einv
    b0,b1,b2,b3 = _four(Q,group,group<G)
    g0,g1,g2,g3 = _four(Q+4*G,group,group<G)
    q0,q1,q2,q3 = b0+g0*x*inv,b1+g1*y*inv,b2+g2*z*inv,b3+g3*w*inv
    r0,r1,r2,r3 = _four(DR,row,valid)
    a,da = _area_vjp(NA,DA,OA,row,valid,scale*(r1*q0-r0*q1),0,N*G)
    b,db = _area_vjp(NA,DA,OA,row,valid,scale*(r2*q0-r0*q2),1,N*G)
    c,dc = _area_vjp(NA,DA,OA,row,valid,scale*(r3*q0-r0*q3),2,N*G)
    d,dd = _area_vjp(NA,DA,OA,row,valid,scale*(r2*q1-r1*q2),3,N*G)
    e,de = _area_vjp(NA,DA,OA,row,valid,scale*(r3*q1-r1*q3),4,N*G)
    f,df = _area_vjp(NA,DA,OA,row,valid,scale*(r3*q2-r2*q3),5,N*G)
    # Transpose of a skew matrix is its negative.
    t0,t1,t2,t3 = _skew(a,b,c,d,e,f,r0,r1,r2,r3)
    k0,k1,k2,k3 = -scale*t0,-scale*t1,-scale*t2,-scale*t3
    # q-gradient dotted with q is exactly the upstream scalar on the scaled read.
    ge = tl.load(DE+row,valid,0.) - .5*einv*einv*(k0*q0+k1*q1+k2*q2+k3*q3)
    tl.store(OE+row,ge,valid)
    norm_grad = .25*inv*inv*inv*(k0*g0*x+k1*g1*y+k2*g2*z+k3*g3*w)
    s0,s1,s2,s3 = _four(DP,row,valid)
    s0 += r0+inv*k0*g0-x*norm_grad
    s1 += r1+inv*k1*g1-y*norm_grad
    s2 += r2+inv*k2*g2-z*norm_grad
    s3 += r3+inv*k3*g3-w*norm_grad
    # Backpropagate the six terms 0.5*(h_i*u_j-h_j*u_i).
    t0,t1,t2,t3 = _skew(da,db,dc,dd,de,df,u0,u1,u2,u3)
    _store_four(OP,row,s0-.5*t0,s1-.5*t1,s2-.5*t2,s3-.5*t3,valid)
    t0,t1,t2,t3 = _skew(da,db,dc,dd,de,df,h0,h1,h2,h3)
    _store_four(OU,row,s0+.5*(t0+ge*u0),s1+.5*(t1+ge*u1),
                    s2+.5*(t2+ge*u2),s3+.5*(t3+ge*u3),valid)
    # Reduce over several tokens before emitting FP32 parameter gradients.
    outrow = tl.program_id(1)*2*G+group
    _store_four(OQ,outrow,tl.sum(k0,0),tl.sum(k1,0),tl.sum(k2,0),tl.sum(k3,0),group<G)
    _store_four(OQ,outrow+G,tl.sum(k0*x*inv,0),tl.sum(k1*y*inv,0),
                tl.sum(k2*z*inv,0),tl.sum(k3*w*inv,0),group<G)


class DepthArea(torch.autograd.Function):
    @staticmethod
    def forward(ctx, endpoint, area, energy, update, controls):
        update = update.contiguous()
        groups = controls.size(1)
        tokens = update.numel()//(4*groups)
        outputs = (torch.empty_like(update),torch.empty_like(endpoint),torch.empty_like(area),torch.empty_like(energy))
        grid = (triton.cdiv(groups,32),triton.cdiv(tokens,8))
        _area_fwd[grid](endpoint,area,energy,update,controls,*outputs,tokens,groups,8,32,enable_fp_fusion=False)
        ctx.save_for_backward(endpoint,update,outputs[2],outputs[3],controls)
        return outputs

    @staticmethod
    def backward(ctx, dr, dp, da, de):
        endpoint, update, area, energy, controls = ctx.saved_tensors
        groups = controls.size(1)
        tokens = update.numel()//(4*groups)
        tiles = triton.cdiv(tokens,8)
        outputs = (torch.empty_like(endpoint),torch.empty_like(update),torch.empty_like(area),torch.empty_like(energy))
        partials = controls.new_empty((tiles,2,groups,4))
        _area_bwd[(triton.cdiv(groups,32),tiles)](endpoint,update,area,energy,controls,
                    dr.contiguous(),dp.contiguous(),da.contiguous(),de.contiguous(),*outputs,partials,
                    tokens,groups,8,32,enable_fp_fusion=False)
        old_endpoint, du, old_area, old_energy = outputs
        return old_endpoint,old_area,old_energy,du,partials.sum(0)


def write(state, update, controls):
    return DepthArea.apply(state[1],state[2],state[3],update,controls)
