"""Evaluate two arc-length samples without stacking the hidden-state history."""
import torch
import triton
import triton.language as tl


@triton.jit
def _brackets(distances, rows, valid, left, width, N: tl.constexpr):
    total = tl.load(distances[N-1]+rows, valid, 0.).to(tl.float32)
    target_l, target_r = left*total, (left+width)*total
    lo = tl.full(rows.shape, 0, tl.int32)
    hi = tl.full(rows.shape, 0, tl.int32)
    frac_l, frac_r = tl.full(rows.shape, 0., tl.float32), tl.full(rows.shape, 0., tl.float32)
    inv_l, inv_r = tl.full(rows.shape, 0., tl.float32), tl.full(rows.shape, 0., tl.float32)
    start = tl.load(distances[0]+rows, valid, 0.).to(tl.float32)
    for j in tl.static_range(N-1):
        end = tl.load(distances[j+1]+rows, valid, 0.).to(tl.float32)
        length = end-start
        inverse = 1./tl.where(length>0., length, 1.)
        at_l = (length>0.) & (target_l>=start) & ((target_l<end) | (end==total))
        at_r = (length>0.) & (target_r>=start) & ((target_r<end) | (end==total))
        lo, hi = tl.where(at_l, j, lo), tl.where(at_r, j, hi)
        frac_l = tl.where(at_l, (target_l-start)*inverse, frac_l)
        frac_r = tl.where(at_r, (target_r-start)*inverse, frac_r)
        inv_l, inv_r = tl.where(at_l, inverse, inv_l), tl.where(at_r, inverse, inv_r)
        start = end
    return total, lo, hi, frac_l, frac_r, inv_l, inv_r


@triton.jit
def _points(vertices, lo, hi, offsets, valid, N: tl.constexpr):
    # Select the four source pointers for each row before loading any features.
    a, b, c, d = vertices[0], vertices[1], vertices[0], vertices[1]
    for j in tl.static_range(1, N-1):
        a = tl.where(lo==j, vertices[j], a)
        b = tl.where(lo==j, vertices[j+1], b)
        c = tl.where(hi==j, vertices[j], c)
        d = tl.where(hi==j, vertices[j+1], d)
    # A row-valued offset also broadcasts the scalar initial pointer when N=2.
    row_zero = tl.full(lo.shape, 0, tl.int32)
    v0 = tl.load((a+row_zero)[:,None]+offsets, valid, 0.).to(tl.float32)
    v1 = tl.load((b+row_zero)[:,None]+offsets, valid, 0.).to(tl.float32)
    w0 = tl.load((c+row_zero)[:,None]+offsets, valid, 0.).to(tl.float32)
    w1 = tl.load((d+row_zero)[:,None]+offsets, valid, 0.).to(tl.float32)
    return v0, v1, w0, w1


@triton.jit
def _forward(vertices, distances, L, W, OUT, META, M: tl.constexpr, D: tl.constexpr,
             N: tl.constexpr, B: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0)*R + tl.arange(0,R)
    col = tl.arange(0,B)
    valid = (row[:,None]<M) & (col[None,:]<D)
    offsets = row[:,None]*D + col[None,:]
    left = tl.load(L+row, row<M, 0.)
    width = tl.load(W+row, row<M, 1.)
    total, lo, hi, a, b, il, ir = _brackets(distances,row,row<M,left,width,N)
    vl, vl1, vr, vr1 = _points(vertices,lo,hi,offsets,valid,N)
    start = tl.load(vertices[0]+offsets, valid, 0.).to(tl.float32)
    last = tl.load(vertices[N-1]+offsets, valid & (total==0.)[:,None], 0.).to(tl.float32)
    band = (vr+(vr1-vr)*b[:,None]) - (vl+(vl1-vl)*a[:,None])
    tl.store(OUT+offsets, tl.where((total>0.)[:,None], start+band/width[:,None], last), valid)
    tl.store(META+row,lo,row<M)
    tl.store(META+M+row,hi,row<M)
    tl.store(META+2*M+row,a,row<M)
    tl.store(META+3*M+row,b,row<M)
    tl.store(META+4*M+row,il,row<M)
    tl.store(META+5*M+row,ir,row<M)


@triton.jit
def _backward(vertices, dv, ds, L, W, TOTAL, META, DY, DL, DW,
              M: tl.constexpr, D: tl.constexpr, N: tl.constexpr, B: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0)*R+tl.arange(0,R)
    col = tl.arange(0,B)
    offsets = row[:,None]*D+col[None,:]
    valid = (row[:,None]<M) & (col[None,:]<D)
    lo = tl.load(META+row,row<M,0.).to(tl.int32)
    hi = tl.load(META+M+row,row<M,0.).to(tl.int32)
    a, b = tl.load(META+2*M+row,row<M,0.), tl.load(META+3*M+row,row<M,0.)
    il, ir = tl.load(META+4*M+row,row<M,0.), tl.load(META+5*M+row,row<M,0.)
    left, width = tl.load(L+row,row<M,0.), tl.load(W+row,row<M,1.)
    total = tl.load(TOTAL+row,row<M,0.)
    active = total>0.
    dy = tl.load(DY+offsets, valid, 0.).to(tl.float32)
    vl, vl1, vr, vr1 = _points(vertices,lo,hi,offsets,valid,N)
    slope_l = -il*tl.sum(dy*(vl1-vl),1)/width
    slope_r = ir*tl.sum(dy*(vr1-vr),1)/width
    band = (vr+(vr1-vr)*b[:,None])-(vl+(vl1-vl)*a[:,None])
    dw = total*slope_r-tl.sum(dy*band,1)/(width*width)
    tl.store(DL+row,tl.where(active,total*(slope_l+slope_r),0.),row<M)
    tl.store(DW+row,tl.where(active,dw,0.),row<M)
    dt = left*slope_l+(left+width)*slope_r
    for j in tl.static_range(N):
        left_w = tl.where(lo==j,1.-a,0.)+tl.where(lo+1==j,a,0.)
        right_w = tl.where(hi==j,1.-b,0.)+tl.where(hi+1==j,b,0.)
        weight = tl.where(active,(right_w-left_w)/width+(j==0),j==N-1)
        tl.store(dv[j]+offsets,dy*weight[:,None],valid)
        pos = (j==N-1)*dt-left_w*slope_l-right_w*slope_r
        tl.store(ds[j]+row,tl.where(active,pos,0.),row<M)


class IntervalRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, width, *inputs):
        count = len(inputs)//2
        vertices = tuple(v.contiguous() for v in inputs[:count])
        distances = tuple(s.contiguous() for s in inputs[count:])
        left, width = left.contiguous(), width.contiguous()
        rows = left.numel()
        channels = vertices[0].numel()//rows
        out = torch.empty_like(vertices[0])
        meta = left.new_empty((6,rows),dtype=torch.float32)
        _forward[(triton.cdiv(rows,8),)](vertices, distances,left,width,out,meta,
                                         rows,channels,count,triton.next_power_of_2(channels),8,
                                         enable_fp_fusion=False)
        ctx.save_for_backward(left,width,distances[-1],meta,*vertices)
        return out

    @staticmethod
    def backward(ctx, dy):
        left,width,total,meta,*vertices = ctx.saved_tensors
        rows = left.numel()
        channels = vertices[0].numel()//rows
        dv = tuple(torch.empty_like(x) for x in vertices)
        ds = tuple(torch.empty_like(left) for _ in vertices)
        dl,dw = torch.empty_like(left),torch.empty_like(width)
        _backward[(triton.cdiv(rows,8),)](tuple(vertices),dv,ds,left,width,total,meta,dy.contiguous(),dl,dw,
                                          rows,channels,len(vertices),triton.next_power_of_2(channels),8,
                                          enable_fp_fusion=False)
        return dl,dw,*dv,*ds
