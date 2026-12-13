"""Softcapped NTP and its differentiable inner gradient, one Triton program per token."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _ce(X, Outer, Inner, Loss, Grad, DLoss, DGrad, DX,
        V: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    offsets = row * V + j
    x = tl.load(X + offsets, j < V, 0.).to(tl.float32)
    t = libdevice.tanh(x / 15.)
    capped = tl.where(j < V, 15. * t, -float('inf'))
    peak = tl.max(capped, 0)
    e = tl.exp(capped - peak)
    z = tl.sum(e, 0)
    p = e / z
    slope = 1. - t * t
    y = tl.load(Outer + row).to(tl.int32)
    if C > 0:
        observed = tl.load(Inner + row).to(tl.int32)
        delta = p - (j == observed).to(tl.float32)
    if not BACKWARD:
        true_logit = tl.sum(tl.where(j == y, capped, 0.), 0)
        tl.store(Loss + row, tl.where(y == -100, 0., peak - true_logit + tl.log(z)))
        if C > 0:
            tl.store(Grad + offsets, delta * slope / C, j < V)
    else:
        dl = tl.load(DLoss + row)
        dx = tl.where(y == -100, 0., dl) * (p - (j == y).to(tl.float32)) * slope
        if C > 0:
            # HVP through both the softmax covariance and the curvature of tanh.
            u = tl.load(DGrad + offsets, j < V, 0.).to(tl.float32) * slope
            dx += (p * slope * (u - tl.sum(p * u, 0)) - (2. / 15.) * t * delta * u) / C
        tl.store(DX + offsets, dx, j < V)


def _launch(x, y, inner, loss, grad, dl=None, dg=None, dx=None):
    v = x.size(-1)
    _ce[(y.numel(),)](x, y, inner, loss, grad, dl, dg, dx, v,
                      inner.size(1) if inner is not None else 0,
                      triton.next_power_of_2(v), dx is not None, num_warps=16)


class _NTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, inner):
        ctx.save_for_backward(x, y, inner)
        loss = torch.empty_like(y, dtype=torch.float32)
        grad = torch.empty_like(x) if inner is not None else None
        _launch(x, y, inner, loss, grad)
        return loss, grad

    @staticmethod
    def backward(ctx, dl, dg):
        x, y, inner = ctx.saved_tensors
        dx = torch.empty_like(x)
        _launch(x, y, inner, None, None, dl.contiguous(),
                dg.contiguous() if dg is not None else None, dx)
        return dx, None, None


def ntp(logits, targets, observed):
    """[B,C,V] logits. The inner objective sums per-sequence chunk means."""
    return _NTP.apply(logits.contiguous(), targets.contiguous(),
                      None if observed is None else observed.contiguous())
