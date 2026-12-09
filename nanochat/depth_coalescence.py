"""Three ordered residual source groups with tokenwise Ward merging and count-aware reads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ward(a, b, na, nb, D: tl.constexpr):
    diff = a/tl.maximum(na,1.) - b/tl.maximum(nb,1.)
    return na*nb/tl.maximum(na+nb,1.) * tl.sum(diff*diff,1)[:,None]/D


@triton.jit
def _key(s, n, q, D: tl.constexpr):
    inv = tl.rsqrt(tl.sum(s*s,1)[:,None]/D + .0025*tl.maximum(n,1.)*tl.maximum(n,1.))
    return inv, tl.sum(s*q,1)[:,None]*inv*(1./D**.5)


@triton.jit
def _coalesce_fwd(S, N, U, Q, NS, NN, R, CHOICE, G: tl.constexpr, D: tl.constexpr, B: tl.constexpr, TILE: tl.constexpr):
    row = (tl.program_id(0)*TILE + tl.arange(0,TILE))[:,None]
    x = tl.arange(0,B)[None,:]
    base = row*3*D+x
    a = tl.load(S+base, x<D, 0).to(tl.float32)
    b = tl.load(S+base+D, x<D, 0).to(tl.float32)
    c = tl.load(S+base+2*D, x<D, 0).to(tl.float32)
    u = tl.load(U+row*D+x, x<D, 0).to(tl.float32)
    na = tl.load(N+row*3).to(tl.float32)
    nb = tl.load(N+row*3+1).to(tl.float32)
    nc = tl.load(N+row*3+2).to(tl.float32)
    ab = _ward(a,b,na,nb,D)
    bc = _ward(b,c,nb,nc,D)
    cu = _ward(c,u,nc,1.,D)
    merge = tl.where((na==0) | ((ab<=bc) & (ab<=cu)),0,tl.where(bc<=cu,1,2))
    # Sum/round once. The next receiver reads the same stored sources as future layers.
    x0 = tl.where(merge==0,a+b,a).to(S.dtype.element_ty)
    x1 = tl.where(merge==0,c,tl.where(merge==1,b+c,b)).to(S.dtype.element_ty)
    x2 = tl.where(merge==2,c+u,u).to(S.dtype.element_ty)
    n0 = tl.where(merge==0,na+nb,na)
    n1 = tl.where(merge==0,nc,tl.where(merge==1,nb+nc,nb))
    n2 = tl.where(merge==2,nc+1.,1.)
    tl.store(NS+base,x0,x<D)
    tl.store(NS+base+D,x1,x<D)
    tl.store(NS+base+2*D,x2,x<D)
    tl.store(NN+3*row,n0)
    tl.store(NN+3*row+1,n1)
    tl.store(NN+3*row+2,n2)
    tl.store(CHOICE+row,merge)
    q = tl.load(Q+(row%G)*D+x,x<D,0).to(tl.float32)
    v0,v1,v2 = x0.to(tl.float32),x1.to(tl.float32),x2.to(tl.float32)
    _,l0 = _key(v0,n0,q,D)
    _,l1 = _key(v1,n1,q,D)
    _,l2 = _key(v2,n2,q,D)
    # The common centering of all logits cancels in the normalized sum.
    m = tl.maximum(tl.where(n0>0,l0,-float('inf')),tl.maximum(l1,l2))
    w0 = tl.where(n0>0,tl.exp(l0-m),0.)
    w1,w2 = tl.exp(l1-m),tl.exp(l2-m)
    mult = (n0+n1+n2)/(w0*n0+w1*n1+w2*n2)
    tl.store(R+row*D+x,mult*(w0*v0+w1*v1+w2*v2),x<D)


@triton.jit
def _source_grad(v,n,q,inv,logit,w,total,dr,rr,dg,D:tl.constexpr):
    # dr is the incoming read gradient, rr = dot(dr, read) before final BF16 rounding.
    dl = w*(total*tl.sum(dr*v,1)[:,None]-n*rr)
    st = inv*(1./D**.5)
    grad = dg + (total*w)*dr + dl*(st*q - v*(logit*inv*inv/D))
    return grad, (dl*st)*v


@triton.jit
def _coalesce_bwd(S,N,Q,CHOICE,DR,DS,DS_OLD,DU,DQ,G:tl.constexpr,D:tl.constexpr,B:tl.constexpr,TILE:tl.constexpr):
    row = (tl.program_id(0)*TILE + tl.arange(0,TILE))[:,None]
    x = tl.arange(0,B)[None,:]
    base = row*3*D+x
    v0 = tl.load(S+base,x<D,0).to(tl.float32)
    v1 = tl.load(S+base+D,x<D,0).to(tl.float32)
    v2 = tl.load(S+base+2*D,x<D,0).to(tl.float32)
    n0 = tl.load(N+row*3).to(tl.float32)
    n1 = tl.load(N+row*3+1).to(tl.float32)
    n2 = tl.load(N+row*3+2).to(tl.float32)
    q = tl.load(Q+(row%G)*D+x,x<D,0).to(tl.float32)
    i0,l0 = _key(v0,n0,q,D)
    i1,l1 = _key(v1,n1,q,D)
    i2,l2 = _key(v2,n2,q,D)
    m = tl.maximum(tl.where(n0>0,l0,-float('inf')),tl.maximum(l1,l2))
    w0 = tl.where(n0>0,tl.exp(l0-m),0.)
    w1,w2 = tl.exp(l1-m),tl.exp(l2-m)
    iz = 1./(n0*w0+n1*w1+n2*w2)
    w0,w1,w2 = w0*iz,w1*iz,w2*iz
    total = n0+n1+n2
    dr = tl.load(DR+row*D+x,x<D,0).to(tl.float32)
    rr = total*tl.sum(dr*(w0*v0+w1*v1+w2*v2),1)[:,None]
    g0,q0 = _source_grad(v0,n0,q,i0,l0,w0,total,dr,rr,tl.load(DS+base,x<D,0).to(tl.float32),D)
    g1,q1 = _source_grad(v1,n1,q,i1,l1,w1,total,dr,rr,tl.load(DS+base+D,x<D,0).to(tl.float32),D)
    g2,q2 = _source_grad(v2,n2,q,i2,l2,w2,total,dr,rr,tl.load(DS+base+2*D,x<D,0).to(tl.float32),D)
    merge = tl.load(CHOICE+row)
    tl.store(DS_OLD+base,g0,x<D)
    tl.store(DS_OLD+base+D,tl.where(merge==0,g0,g1),x<D)
    tl.store(DS_OLD+base+2*D,tl.where(merge==2,g2,g1),x<D)
    tl.store(DU+row*D+x,g2,x<D)
    tl.store(DQ+row*D+x,q0+q1+q2,x<D)


class Coalesce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sums, counts, update, query):
        groups,width = query.shape
        rows = update.numel()//width
        out, mass, read = torch.empty_like(sums), torch.empty_like(counts), torch.empty_like(update)
        choice = counts.new_empty((rows,), dtype=torch.uint8)
        tile = 8 if rows%8 == 0 else 1
        _coalesce_fwd[(rows//tile,)](sums,counts,update.contiguous(),query,out,mass,read,choice,groups,width,
                               triton.next_power_of_2(width),tile)
        ctx.save_for_backward(out,mass,query,choice)
        ctx.mark_non_differentiable(mass)
        return read,out,mass

    @staticmethod
    def backward(ctx, grad_read, grad_sums, grad_mass):
        sums,counts,query,choice = ctx.saved_tensors
        groups,width = query.shape
        rows = choice.numel()
        ds = torch.empty_like(sums)
        du = torch.empty_like(grad_read, memory_format=torch.contiguous_format)
        dq = query.new_empty((rows//groups,groups,width))
        tile = 8 if rows%8 == 0 else 1
        _coalesce_bwd[(rows//tile,)](sums,counts,query,choice,grad_read.contiguous(),grad_sums.contiguous(),
                               ds,du,dq,groups,width,triton.next_power_of_2(width),tile)
        return ds,None,du,dq.sum(0)


def initial_state(x, groups):
    grouped = x.unflatten(-1,(groups,-1))
    zero = torch.zeros_like(grouped)
    sums = torch.stack((zero,zero,grouped),dim=-2)
    counts = torch.zeros(sums.shape[:-1],device=x.device,dtype=torch.int32)
    counts[...,2] = 1
    return x,sums,counts


def write(state, update, query):
    return Coalesce.apply(state[1],state[2],update,query)
