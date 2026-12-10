"""Deposit a write at its two neighboring deadlines, with the transpose gather in backward."""
import os
import torch
import triton
import triton.language as tl
from nanochat.frame_expiry_triton import _gates, _bcast

FW_TILE, FW_WARPS, BW_TILE, BW_WARPS = map(int, os.environ.get(
    "NANOCHAT_DURATION_TILES","4,4,8,4").split(","))


@triton.jit
def _select(slots, index):
    address = slots[0].to(tl.int64) + 0*index.to(tl.int64)
    for j in tl.static_range(1, len(slots)):
        address = tl.where(index == j, slots[j].to(tl.int64), address)
    return address.to(tl.pointer_type(tl.float32))


@triton.jit
def _schedule(M, L, slots, DM, DL, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offsets = row*WIDTH + col
    span = tl.load(L+row)
    low = tl.floor(span).to(tl.int32)-1
    frac = span-(low+1)
    first = _select(slots, low) + offsets
    second = _select(slots, low+1) + offsets
    m = tl.load(M+offsets, col<WIDTH, 0.).to(tl.float32)
    g0 = tl.load(first, (low<len(slots)) & (col<WIDTH), 0.)
    g1 = tl.load(second, (low+1<len(slots)) & (col<WIDTH), 0.)
    if BACKWARD:
        tl.store(DM+offsets, g0*(1.-frac)+g1*frac, col<WIDTH)
        # At an integer use the right derivative, including the next, currently zero, share.
        tl.store(DL+row, tl.sum(m*(g1-g0),0))
    else:
        tl.store(first, g0 + m*(1.-frac), (low<len(slots)) & (col<WIDTH))
        tl.store(second, g1 + m*frac, (low+1<len(slots)) & (col<WIDTH))


class Schedule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, medium, life, *slots):
        medium = medium.contiguous()
        rows, width = medium.numel()//medium.size(-1), medium.size(-1)
        _schedule[(rows,)](medium, life, slots, medium, life, width, triton.next_power_of_2(width), False,
                           num_warps=4)
        ctx.mark_dirty(*slots)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(medium, life)
        return slots

    @staticmethod
    def backward(ctx, *grads):
        medium, life = ctx.saved_tensors
        if not any(g is not None for g in grads):
            return None, None, *grads
        zero = torch.zeros_like(medium, dtype=torch.float32) if any(g is None for g in grads) else None
        slots = tuple(zero if g is None else g.contiguous() for g in grads)
        dm, dl = torch.empty_like(medium), torch.empty_like(life)
        rows, width = medium.numel()//medium.size(-1), medium.size(-1)
        _schedule[(rows,)](medium, life, slots, dm, dl, width, triton.next_power_of_2(width), True,
                           num_warps=4)
        # Every future slot is an additive accumulator, with identity Jacobian to its old value.
        return dm, dl, *grads


# The ordinary training path needs only the updated states and the next reader's
# input. Keep short/medium writes, timestamps and the due-now sum in registers.



@triton.jit
def _clock(u, K, sites: tl.constexpr, D: tl.constexpr, TOKEN: tl.constexpr):
    if TOKEN:
        weight = tl.load(K + tl.arange(0,D))
        inv = tl.rsqrt(.25 + tl.sum(u*u,1)/D)
        dot = tl.sum(u*weight[None,:],1)
        raw = 4. + (tl.load(K+D) + dot*(inv/tl.sqrt(D*1.)))
    else:
        raw = 4. + tl.load(K) + tl.full((u.shape[0],),0,tl.float32)
        inv = tl.full((u.shape[0],),1,tl.float32)
        dot = tl.full((u.shape[0],),0,tl.float32)
    life = tl.minimum(tl.maximum(1.,raw),sites)
    base = tl.floor(life)
    return base.to(tl.int32)-1, life-base, raw, inv, dot


@triton.jit
def _rounded(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _fused_forward(V, N, L, U, W, K, GAIN, slots, Y, NEAR, LATER, Q,
                   ROWS:tl.constexpr, G:tl.constexpr, C:tl.constexpr, SITES:tl.constexpr,
                   TOKEN:tl.constexpr, HEAD:tl.constexpr, T:tl.constexpr):
    rows = tl.program_id(0)*T + tl.arange(0,T)
    channels = tl.arange(0,G*C)
    ix = rows[:,None]*(G*C)+channels[None,:]
    valid = rows[:,None]<ROWS
    u = tl.load(U+ix,valid,0.).to(tl.float32)
    a,b,_ = _gates(u,W,T,G,C)
    medium = _rounded(u*_bcast((1.-a)*b,T,G,C))
    lo,f,_,_,_ = _clock(u,K,SITES,G*C,TOKEN)
    due = tl.load(slots[0]+ix,valid,0.)
    if len(slots)>1:
        # Slot zero is consumed by this write and never mutated. Each row owns its deposits.
        first = _select(slots,lo)[:,None]+ix
        second = _select(slots,lo+1)[:,None]+ix
        has_first = valid & ((lo>0)&(lo<len(slots)))[:,None]
        has_second = valid & (lo+1<len(slots))[:,None]
        x = tl.load(first,has_first,0.)
        z = tl.load(second,has_second,0.)
        tl.store(first,x+medium*(1.-f[:,None]),has_first)
        tl.store(second,z+medium*f[:,None],has_second)
    due += tl.where(lo[:,None]==0, medium*(1.-f[:,None]), 0.)
    visible = _rounded(tl.load(V+ix,valid,0.).to(tl.float32) + u - tl.load(N+ix,valid,0.).to(tl.float32))
    near = _rounded(u*_bcast(a,T,G,C) + due)
    later = tl.load(L+ix,valid,0.) + medium - due
    if HEAD:
        query = visible - near - later
    else:
        gn = 4.*tl.sigmoid(2.*tl.load(GAIN+channels))-2.
        gl = 4.*tl.sigmoid(2.*tl.load(GAIN+G*C+channels))-2.
        query = visible + near*gn[None,:] + later*gl[None,:]
    tl.store(Y+ix,visible,valid)
    tl.store(NEAR+ix,near,valid)
    tl.store(LATER+ix,later,valid)
    tl.store(Q+ix,query,valid)


@triton.jit
def _fused_backward(U,W,K,GAIN,NEAR,LATER,DV,DN,DL,DQ,slots,OY,ON,OL,OU,OD,DP,
                    ROWS:tl.constexpr,G:tl.constexpr,C:tl.constexpr,SITES:tl.constexpr,
                    TOKEN:tl.constexpr,HEAD:tl.constexpr,HAS_V:tl.constexpr,HAS_N:tl.constexpr,
                    HAS_L:tl.constexpr,HAS_Q:tl.constexpr,T:tl.constexpr):
    d:tl.constexpr=G*C
    block=tl.program_id(0)
    rows=block*T+tl.arange(0,T)
    ch=tl.arange(0,d)
    ix=rows[:,None]*d+ch[None,:]
    valid=rows[:,None]<ROWS
    u=tl.load(U+ix,valid,0.).to(tl.float32)
    # In the reference graph both visible and near have BF16 adjoint boundaries.
    gv=tl.full((T,d),0,tl.float32)
    gn=tl.full((T,d),0,tl.float32)
    gl=tl.full((T,d),0,tl.float32)
    if HAS_V:
        gv=tl.load(DV+ix,valid,0.).to(tl.float32)
    if HAS_N:
        gn=tl.load(DN+ix,valid,0.).to(tl.float32)
    if HAS_L:
        gl=tl.load(DL+ix,valid,0.).to(tl.float32)
    gq=tl.full((T,d),0,tl.float32)
    if HAS_Q:
        gq=tl.load(DQ+ix,valid,0.).to(tl.float32)
    gv=_rounded(gv+gq)
    E:tl.constexpr=2*G*(C+1)
    CK:tl.constexpr=(d+1 if TOKEN else 1)
    P:tl.constexpr=E+CK+(0 if HEAD else 2*d)
    base=DP+block*P
    if HEAD:
        gn=_rounded(gn-gq)
        gl=gl-gq
    else:
        n=tl.load(NEAR+ix,valid,0.).to(tl.float32)
        l=tl.load(LATER+ix,valid,0.)
        tn=2.*tl.sigmoid(2.*tl.load(GAIN+ch))-1.
        tt=2.*tl.sigmoid(2.*tl.load(GAIN+d+ch))-1.
        gn=_rounded(gn+_rounded(gq*(2.*tn[None,:])))
        gl=gl+gq*(2.*tt[None,:])
        tl.store(base+E+CK+ch,tl.sum(gq*n,0)*2.*(1.-tn*tn))
        tl.store(base+E+CK+d+ch,tl.sum(gq*l,0)*2.*(1.-tt*tt))
    due_grad=gn-gl
    tl.store(OY+ix,gv,valid)
    tl.store(ON+ix,-gv,valid)
    tl.store(OL+ix,gl,valid)
    tl.store(OD+ix,due_grad,valid)

    lo,f,raw,inv_clock,dot_clock=_clock(u,K,SITES,d,TOKEN)
    # The first logical deadline has its local cotangent in registers.
    g0=tl.where(lo[:,None]==0,due_grad,0.)
    g1=tl.full((T,d),0.,tl.float32)
    if len(slots)>0:
        ptr0=_select(slots,lo-1)[:,None]+ix
        ptr1=_select(slots,lo)[:,None]+ix
        g0+=tl.load(ptr0,valid & ((lo>0)&(lo<=len(slots)))[:,None],0.)
        g1=tl.load(ptr1,valid & (lo<len(slots))[:,None],0.)
    gm=_rounded(_rounded(g0*(1.-f[:,None])+g1*f[:,None])+_rounded(gl))
    a,b,inv=_gates(u,W,T,G,C)
    short=_bcast(a,T,G,C)
    medium=_bcast((1.-a)*b,T,G,C)
    dl=tl.sum(_rounded(u*medium)*(g1-g0),1)
    dl=tl.where((raw>=1.)&(raw<=SITES),dl,0.)
    ds0=tl.sum(tl.reshape(u*gn,(T,G,C)),2)
    ds1=tl.sum(tl.reshape(u*gm,(T,G,C)),2)
    z0=(ds0-b*ds1)*a*(1.-a)
    z1=ds1*(1.-a)*b*(1.-b)
    scale=inv/tl.sqrt(C*1.)
    p0=_bcast(z0*scale,T,G,C)
    p1=_bcast(z1*scale,T,G,C)
    off=2*(ch//C)*(C+1)+ch%C
    seed=p0*tl.load(W+off)[None,:]+p1*tl.load(W+off+C+1)[None,:]
    radial=tl.sum(tl.reshape(u*seed,(T,G,C)),2)*inv*inv/C
    du=gn*short+gm*medium+seed-u*_bcast(radial,T,G,C)
    tl.store(base+off,tl.sum(p0*u,0))
    tl.store(base+off+C+1,tl.sum(p1*u,0))
    biases=2*tl.arange(0,G)*(C+1)+C
    tl.store(base+biases,tl.sum(z0,0))
    tl.store(base+biases+C+1,tl.sum(z1,0))
    if TOKEN:
        coeff=dl*inv_clock/tl.sqrt(d*1.)
        radial_clock=dot_clock*inv_clock*inv_clock/d
        du+=coeff[:,None]*(tl.load(K+ch)[None,:]-u*radial_clock[:,None])
        tl.store(base+E+ch,tl.sum(coeff[:,None]*u,0))
    tl.store(base+E+CK-1,tl.sum(dl,0))
    tl.store(OU+ix,gv+du,valid)


class FusedDurationWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, visible, near, later, update, expiry, clock, gain, sites, due, *future):
        rows=update.numel()//update.size(-1)
        groups=expiry.size(0)
        width=update.size(-1)//groups
        y,n,q=(torch.empty_like(update) for _ in range(3))
        l=torch.empty_like(later)
        tile=FW_TILE
        _fused_forward[(triton.cdiv(rows,tile),)](
            visible,near,later,update,expiry,clock,gain if gain is not None else clock,
            (due,*future),y,n,l,q,rows,groups,width,sites,clock.numel()>1,gain is None,tile,
            num_warps=FW_WARPS,enable_fp_fusion=False)
        if future:
            ctx.mark_dirty(*future)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(update,expiry,clock,gain,n,l)
        ctx.sites=sites
        return y,n,l,q,*future

    @staticmethod
    def backward(ctx,gv,gn,gl,gq,*future):
        u,w,k,gain,n,l=ctx.saved_tensors
        rows=u.numel()//u.size(-1)
        groups=w.size(0)
        width=u.size(-1)//groups
        dv,dn,du=(torch.empty_like(u) for _ in range(3))
        dl,ddue=(torch.empty_like(l) for _ in range(2))
        tile=BW_TILE
        blocks=triton.cdiv(rows,tile)
        params=w.new_empty((blocks,w.numel()+k.numel()+(gain.numel() if gain is not None else 0)))
        # A pruned branch can leave an unused slot without a cotangent.
        zero=torch.zeros_like(l) if any(g is None for g in future) else None
        slots=tuple(zero if g is None else g.contiguous() for g in future)
        grads=tuple(u if g is None else g.contiguous() for g in (gv,gn,gl,gq))
        _fused_backward[(blocks,)](
            u,w,k,gain if gain is not None else k,n,l,*grads,slots,dv,dn,dl,du,ddue,params,
            rows,groups,width,ctx.sites,k.numel()>1,gain is None,gv is not None,gn is not None,
            gl is not None,gq is not None,tile,num_warps=BW_WARPS,enable_fp_fusion=False)
        packed=params.sum(0)
        dw=packed[:w.numel()].view_as(w)
        dk=packed[w.numel():w.numel()+k.numel()]
        dg=None if gain is None else packed[w.numel()+k.numel():].view_as(gain)
        return dv,dn,dl,du,dw,dk,dg,None,ddue,*future
