"""Fused BF16 state boundary for updates to four prospective read vectors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _load_scalar(P, row, field: tl.constexpr, N):
    return tl.load(P + row*11 + field, row < N, 0.)[:, None]


@triton.jit
def _features(P, row, a, f, z0, z1, z2, N):
    gain = _load_scalar(P, row, 0, N)
    delta0 = _load_scalar(P, row, 1, N)
    delta1 = _load_scalar(P, row, 2, N)
    delta2 = _load_scalar(P, row, 3, N)
    scale = _load_scalar(P, row, 4, N)
    gap = gain*(a+f) + delta0*z0 + delta1*z1 + delta2*z2
    return gap, scale*gap


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _update_rows(C, A, F, Z0, Z1, Z2, P, H, CN, Y0, Y1, Y2,
                 N, D: tl.constexpr, TILE: tl.constexpr, WIDTH: tl.constexpr):
    r = tl.program_id(0)*TILE + tl.arange(0, TILE)
    col = tl.arange(0, WIDTH)
    i = r[:, None]*D + col[None, :]
    mask = (r[:, None]<N) & (col[None, :]<D)
    c = tl.load(C+i, mask, 0.).to(tl.float32)
    a = tl.load(A+i, mask, 0.).to(tl.float32)
    f = tl.load(F+i, mask, 0.).to(tl.float32)
    z0 = tl.load(Z0+i, mask, 0.).to(tl.float32)
    z1 = tl.load(Z1+i, mask, 0.).to(tl.float32)
    z2 = tl.load(Z2+i, mask, 0.).to(tl.float32)
    gap, change = _features(P, r, a, f, z0, z1, z2, N)
    # Match each BF16 residual addition and the BF16 stored axes.
    common = _bf(_bf(_bf(c+a)+f)+change)
    y0 = _bf(z0 + _load_scalar(P, r, 5, N)*change)
    y1 = _bf(z1 + _load_scalar(P, r, 6, N)*change)
    y2 = _bf(z2 + _load_scalar(P, r, 7, N)*change)
    h = common + _load_scalar(P, r, 8, N)*y0 + _load_scalar(P, r, 9, N)*y1 + _load_scalar(P, r, 10, N)*y2
    tl.store(H+i, h, mask)
    tl.store(CN+i, common, mask)
    tl.store(Y0+i, y0, mask)
    tl.store(Y1+i, y1, mask)
    tl.store(Y2+i, y2, mask)


@triton.jit
def _backward_rows(A, F, Z0, Z1, Z2, P, GH, GC, GY0, GY1, GY2,
                   DC, DA, DF, DZ0, DZ1, DZ2, DP,
                   N, D: tl.constexpr, TILE: tl.constexpr, WIDTH: tl.constexpr):
    r = tl.program_id(0)*TILE + tl.arange(0, TILE)
    col = tl.arange(0, WIDTH)
    i = r[:, None]*D + col[None, :]
    mask = (r[:, None]<N) & (col[None, :]<D)
    a = tl.load(A+i, mask, 0.).to(tl.float32)
    f = tl.load(F+i, mask, 0.).to(tl.float32)
    z0 = tl.load(Z0+i, mask, 0.).to(tl.float32)
    z1 = tl.load(Z1+i, mask, 0.).to(tl.float32)
    z2 = tl.load(Z2+i, mask, 0.).to(tl.float32)
    # Fold the downstream read gradient into each new axis before differentiating the write.
    gh = tl.load(GH+i, mask, 0.).to(tl.float32)
    gc = _bf(tl.load(GC+i, mask, 0.).to(tl.float32) + gh)
    gy0 = _bf(tl.load(GY0+i, mask, 0.).to(tl.float32) + _bf(_load_scalar(P,r,8,N)*gh))
    gy1 = _bf(tl.load(GY1+i, mask, 0.).to(tl.float32) + _bf(_load_scalar(P,r,9,N)*gh))
    gy2 = _bf(tl.load(GY2+i, mask, 0.).to(tl.float32) + _bf(_load_scalar(P,r,10,N)*gh))
    tilt0, tilt1, tilt2 = _load_scalar(P,r,5,N), _load_scalar(P,r,6,N), _load_scalar(P,r,7,N)
    gchange = gc + gy0*tilt0 + gy1*tilt1 + gy2*tilt2
    ggap = _load_scalar(P,r,4,N)*gchange
    gap, change = _features(P,r,a,f,z0,z1,z2,N)
    branch_gradient = gc + _bf(_load_scalar(P,r,0,N)*ggap)
    tl.store(DC+i, gc, mask)
    tl.store(DA+i, branch_gradient, mask)
    tl.store(DF+i, branch_gradient, mask)
    tl.store(DZ0+i, gy0 + _bf(_load_scalar(P,r,1,N)*ggap), mask)
    tl.store(DZ1+i, gy1 + _bf(_load_scalar(P,r,2,N)*ggap), mask)
    tl.store(DZ2+i, gy2 + _bf(_load_scalar(P,r,3,N)*ggap), mask)
    # Coefficient reductions are local to one token row.
    row = DP + r*11
    tl.store(row, tl.sum(ggap*(a+f), axis=1), r<N)
    tl.store(row+1, tl.sum(ggap*z0, axis=1), r<N)
    tl.store(row+2, tl.sum(ggap*z1, axis=1), r<N)
    tl.store(row+3, tl.sum(ggap*z2, axis=1), r<N)
    tl.store(row+4, tl.sum(gchange*gap, axis=1), r<N)
    tl.store(row+5, tl.sum(gy0*change, axis=1), r<N)
    tl.store(row+6, tl.sum(gy1*change, axis=1), r<N)
    tl.store(row+7, tl.sum(gy2*change, axis=1), r<N)
    tl.store(row+8, tl.sum(gh*_bf(z0+tilt0*change), axis=1), r<N)
    tl.store(row+9, tl.sum(gh*_bf(z1+tilt1*change), axis=1), r<N)
    tl.store(row+10, tl.sum(gh*_bf(z2+tilt2*change), axis=1), r<N)


class ProspectiveWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, common, attn, mlp, z0, z1, z2, coefficients):
        inputs = tuple(x.contiguous() for x in (common, attn, mlp, z0, z1, z2, coefficients))
        width = common.size(-1)
        rows = common.numel() // width
        outputs = tuple(torch.empty_like(inputs[0]) for _ in range(5))
        _update_rows[(triton.cdiv(rows, 4),)](*inputs, *outputs, rows, width, 4, triton.next_power_of_2(width),
                                               enable_fp_fusion=False)
        ctx.save_for_backward(*inputs[1:])
        return outputs

    @staticmethod
    def backward(ctx, *gradients):
        attn, mlp, z0, z1, z2, coefficients = ctx.saved_tensors
        width = attn.size(-1)
        rows = attn.numel() // width
        outputs = tuple(torch.empty_like(attn) for _ in range(6)) + (torch.empty_like(coefficients),)
        _backward_rows[(triton.cdiv(rows, 4),)](attn, mlp, z0, z1, z2, coefficients,
                *(x.contiguous() for x in gradients), *outputs, rows, width, 4, triton.next_power_of_2(width),
                enable_fp_fusion=False)
        return outputs
