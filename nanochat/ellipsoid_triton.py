"""Fused pairwise residual moments and the analytical derivative of their readout."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pair(X, r, p, mask, P: tl.constexpr):
    off = r[:, None] * (2*P) + p[None, :] * 2
    return tl.load(X + off, mask, 0.).to(tl.float32), tl.load(X + off + 1, mask, 0.).to(tl.float32)


@triton.jit
def _store_pair(X, r, p, mask, a, b, P: tl.constexpr):
    off = r[:, None] * (2*P) + p[None, :] * 2
    tl.store(X + off, a, mask)
    tl.store(X + off + 1, b, mask)


@triton.jit
def _evaluate(x, y, xx, xy, yy, W, RADIUS, p, P: tl.constexpr):
    inv = tl.rsqrt(tl.sum(x*x+y*y, axis=1)/(2*P) + 1.e-5)
    nx, ny = x*inv[:, None], y*inv[:, None]
    w00, w01 = tl.load(W+6*p,p<P,0), tl.load(W+6*p+1,p<P,0)
    w10, w11 = tl.load(W+6*p+3,p<P,0), tl.load(W+6*p+4,p<P,0)
    qx = nx*w00[None,:] + ny*w01[None,:] + tl.load(W+6*p+2,p<P,0)[None,:]
    qy = nx*w10[None,:] + ny*w11[None,:] + tl.load(W+6*p+5,p<P,0)[None,:]
    ax, ay = xx*qx+xy*qy, xy*qx+yy*qy
    energy = ax*qx+ay*qy
    denom = 1.+tl.maximum(0.,energy)
    scale = tl.load(RADIUS)*tl.rsqrt(denom)
    return inv, nx, ny, qx, qy, ax, ay, energy, denom, scale


@triton.jit
def _forward(M, F, C, W, RADIUS, OUT, MN, CN, N, P: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    r = tl.program_id(0)*ROWS + tl.arange(0,ROWS)
    p = tl.arange(0,WIDTH)
    mask = (r[:,None]<N)&(p[None,:]<P)
    mx,my = _pair(M,r,p,mask,P)
    fx,fy = _pair(F,r,p,mask,P)
    x = (mx+fx).to(tl.bfloat16).to(tl.float32)
    y = (my+fy).to(tl.bfloat16).to(tl.float32)
    off = r[:,None]*(3*P) + p[None,:]
    xx = tl.load(C+off,mask,0.) + fx*fx
    xy = tl.load(C+off+P,mask,0.) + fx*fy
    yy = tl.load(C+off+2*P,mask,0.) + fy*fy
    tl.store(CN+off,xx,mask)
    tl.store(CN+off+P,xy,mask)
    tl.store(CN+off+2*P,yy,mask)
    inv,nx,ny,qx,qy,ax,ay,energy,denom,scale = _evaluate(x,y,xx,xy,yy,W,RADIUS,p,P)
    _store_pair(MN,r,p,mask,x,y,P)
    _store_pair(OUT,r,p,mask,x+scale*ax,y+scale*ay,P)


@triton.jit
def _backward(MN, F, CN, W, RADIUS, DO, DMN, DCN, DM, DF, DC, PARTIAL,
              N, P: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    idx = tl.program_id(0)
    r = idx*ROWS + tl.arange(0,ROWS)
    p = tl.arange(0,WIDTH)
    mask = (r[:,None]<N)&(p[None,:]<P)
    x,y = _pair(MN,r,p,mask,P)
    gx,gy = _pair(DO,r,p,mask,P)
    off = r[:,None]*(3*P) + p[None,:]
    xx,xy,yy = tl.load(CN+off,mask,0.),tl.load(CN+off+P,mask,0.),tl.load(CN+off+2*P,mask,0.)
    inv,nx,ny,qx,qy,ax,ay,energy,denom,scale = _evaluate(x,y,xx,xy,yy,W,RADIUS,p,P)
    coeff = tl.where(energy>=0.,-scale*(gx*ax+gy*ay)/denom,0.)
    du = scale*(xx*gx+xy*gy)+coeff*ax
    dv = scale*(xy*gx+yy*gy)+coeff*ay
    gu = du*tl.load(W+6*p,p<P,0)[None,:] + dv*tl.load(W+6*p+3,p<P,0)[None,:]
    gv = du*tl.load(W+6*p+1,p<P,0)[None,:] + dv*tl.load(W+6*p+4,p<P,0)[None,:]
    inner = tl.sum(nx*gu+ny*gv,axis=1)/(2*P)
    omx,omy = _pair(DMN,r,p,mask,P)
    dx = omx + (gx+inv[:,None]*(gu-nx*inner[:,None])).to(tl.bfloat16).to(tl.float32)
    dy = omy + (gy+inv[:,None]*(gv-ny*inner[:,None])).to(tl.bfloat16).to(tl.float32)
    dx,dy = dx.to(tl.bfloat16).to(tl.float32),dy.to(tl.bfloat16).to(tl.float32)
    gxx = tl.load(DCN+off,mask,0.) + scale*gx*qx + .5*coeff*qx*qx
    gxy = tl.load(DCN+off+P,mask,0.) + scale*(gx*qy+gy*qx) + coeff*qx*qy
    gyy = tl.load(DCN+off+2*P,mask,0.) + scale*gy*qy + .5*coeff*qy*qy
    tl.store(DC+off,gxx,mask)
    tl.store(DC+off+P,gxy,mask)
    tl.store(DC+off+2*P,gyy,mask)
    _store_pair(DM,r,p,mask,dx,dy,P)
    fx,fy = _pair(F,r,p,mask,P)
    df0 = (2.*fx*gxx+fy*gxy).to(tl.bfloat16).to(tl.float32)
    df1 = (2.*fy*gyy+fx*gxy).to(tl.bfloat16).to(tl.float32)
    _store_pair(DF,r,p,mask,dx+df0,dy+df1,P)
    ptr = PARTIAL + idx*6*P + p*6
    tl.store(ptr,tl.sum(du*nx,axis=0),p<P)
    tl.store(ptr+1,tl.sum(du*ny,axis=0),p<P)
    tl.store(ptr+2,tl.sum(du,axis=0),p<P)
    tl.store(ptr+3,tl.sum(dv*nx,axis=0),p<P)
    tl.store(ptr+4,tl.sum(dv*ny,axis=0),p<P)
    tl.store(ptr+5,tl.sum(dv,axis=0),p<P)


class PairWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mean, update, moment, controls, radius):
        mean, update, moment = mean.contiguous(), update.contiguous(), moment.contiguous()
        controls = controls.contiguous()
        width = mean.size(-1)
        rows, pairs = mean.numel() // width, width // 2
        output, new_mean, new_moment = torch.empty_like(mean), torch.empty_like(mean), torch.empty_like(moment)
        _forward[(triton.cdiv(rows, 8),)](mean, update, moment, controls, radius, output, new_mean, new_moment,
                                          rows, pairs, 8, triton.next_power_of_2(pairs), enable_fp_fusion=False)
        ctx.save_for_backward(new_mean, update, new_moment, controls, radius)
        return output, new_mean, new_moment

    @staticmethod
    def backward(ctx, grad_output, grad_mean, grad_moment):
        mean, update, moment, controls, radius = ctx.saved_tensors
        width = mean.size(-1)
        rows, pairs = mean.numel() // width, width // 2
        tiles = triton.cdiv(rows, 8)
        dm, df, dc = torch.empty_like(mean), torch.empty_like(update), torch.empty_like(moment)
        partial = controls.new_empty((tiles, *controls.shape))
        _backward[(tiles,)](mean, update, moment, controls, radius,
                            grad_output.contiguous(), grad_mean.contiguous(), grad_moment.contiguous(),
                            dm, df, dc, partial, rows, pairs, 8, triton.next_power_of_2(pairs), enable_fp_fusion=False)
        return dm, df, dc, partial.sum(0), None
