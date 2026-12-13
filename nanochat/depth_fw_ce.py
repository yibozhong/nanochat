"""Softcapped NTP and its differentiable inner gradient, one Triton program per token."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _ce(X, Outer, Inner, Loss, Grad, Inv, DLoss, DGrad, DX,
        V: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    y = tl.load(Outer + row).to(tl.int32)
    if C > 0:
        observed = tl.load(Inner + row).to(tl.int32)
    if BACKWARD:
        inv = tl.load(Inv + row)
        dl = tl.where(y == -100, 0., tl.load(DLoss + row))
    # The cap bounds every exponent to [-15,15]. A single FP32 sum is
    # sufficient. Tiling avoids keeping 32K activations live in registers.
    if not BACKWARD or C > 0:
        acc = tl.zeros((BLOCK,), tl.float32)
        for start in tl.range(0, V, BLOCK, num_stages=1):
            j = start + lane
            offsets = row * V + j
            x = tl.load(X + offsets, j < V, 0.).to(tl.float32)
            t = libdevice.tanh(x / 15.)
            e = tl.where(j < V, tl.exp(15. * t), 0.)
            if BACKWARD:
                u = tl.load(DGrad + offsets, j < V, 0.).to(tl.float32)
                acc += e * u * (1. - t * t)
            else:
                acc += e
        total = tl.sum(acc, 0)
        if BACKWARD:
            dot = total * inv
        else:
            inv = 1. / total
            truth = tl.load(X + row * V + y, (y >= 0) & (y < V), 0.).to(tl.float32)
            ce = tl.log(total) - 15. * libdevice.tanh(truth / 15.)
            tl.store(Loss + row, tl.where(y == -100, 0., ce))
            tl.store(Inv + row, inv)
    if BACKWARD or C > 0:
        for start in tl.range(0, V, BLOCK, num_stages=1):
            j = start + lane
            offsets = row * V + j
            x = tl.load(X + offsets, j < V, 0.).to(tl.float32)
            t = libdevice.tanh(x / 15.)
            p = tl.exp(15. * t) * inv
            slope = 1. - t * t
            if C > 0:
                delta = p - (j == observed).to(tl.float32)
            if not BACKWARD:
                tl.store(Grad + offsets, delta * slope / C, j < V)
            else:
                dx = dl * (p - (j == y).to(tl.float32)) * slope
                if C > 0:
                    # Both softmax covariance and softcap curvature contribute.
                    u = tl.load(DGrad + offsets, j < V, 0.).to(tl.float32) * slope
                    dx += (p * slope * (u - dot) - (2. / 15.) * t * delta * u) / C
                tl.store(DX + offsets, dx, j < V)


def _launch(x, y, inner, loss, grad, inv, dl=None, dg=None, dx=None):
    v = x.size(-1)
    _ce[(y.numel(),)](x, y, inner, loss, grad, inv, dl, dg, dx, v,
                      inner.size(1) if inner is not None else 0,
                      min(2048, triton.next_power_of_2(v)), dx is not None, num_warps=4)


class _NTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, inner):
        loss = torch.empty_like(y, dtype=torch.float32)
        grad = torch.empty_like(x) if inner is not None else None
        inv = torch.empty_like(loss)
        _launch(x, y, inner, loss, grad, inv)
        ctx.save_for_backward(x, y, inner, inv)
        return loss, grad

    @staticmethod
    def backward(ctx, dl, dg):
        x, y, inner, inv = ctx.saved_tensors
        dx = torch.empty_like(x)
        _launch(x, y, inner, None, None, inv, dl.contiguous(),
                dg.contiguous() if dg is not None else None, dx)
        return dx, None, None


def ntp(logits, targets, observed):
    """[B,C,V] logits. The inner objective sums per-sequence chunk means."""
    return _NTP.apply(logits.contiguous(), targets.contiguous(),
                      None if observed is None else observed.contiguous())
