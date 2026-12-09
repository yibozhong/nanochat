"""Accumulate context in the fixed tangent plane at the input token."""

import math
import torch


def chart_basis(embedding):
    e = embedding if embedding.dtype == torch.float64 else embedding.float()
    radius_sq = e.square().mean(-1, keepdim=True)
    safe_radius_sq = torch.where(radius_sq > 0, radius_sq, 1.)
    inv_radius_sq = torch.where(radius_sq > 0, safe_radius_sq.reciprocal(), 0.)
    return e, inv_radius_sq


def chart_write(anchor, displacement, proposal, mode='stereographic'):
    e, inv_radius_sq = anchor
    f = proposal.to(e.dtype)
    v = displacement + (f - ((f * e).mean(-1, keepdim=True) * inv_radius_sq) * e)
    r2 = v.square().mean(-1, keepdim=True) * inv_radius_sq
    if mode == 'stereographic':
        q = .25 * r2
        h = ((1. - q) * e + v) / (1. + q)
    elif mode == 'hemisphere':
        h = (e + v) * torch.rsqrt(1. + r2)
    elif mode == 'exponential':
        near_zero = r2 < 1e-6
        r = torch.where(near_zero, 1., r2).sqrt()
        cosine = torch.where(near_zero, 1. - .5*r2, r.cos())
        sinc = torch.where(near_zero, 1. - r2/6., torch.sinc(r / math.pi))
        h = cosine * e + sinc * v
    else:
        raise ValueError(f'Unknown lexical tangent chart: {mode}')
    return h.to(proposal.dtype), v
