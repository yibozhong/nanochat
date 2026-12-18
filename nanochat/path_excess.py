"""Preserve the post-attention FFN and add its path integral minus midpoint."""

import torch


def path_integral(a, b):
    """Mean squared ReLU along a straight segment in FFN preactivation space."""
    # The polynomial also gives the two correct partials at a == b >= 0.
    both = (a >= 0) & (b >= 0)
    polynomial = a.square() + a*b + b.square()
    # On a crossing, only peak / |b-a| of the segment is positive. Keep
    # the divisor nonzero even on inactive branches of torch.where.
    peak = torch.maximum(a, b).relu()
    span = torch.where((a < 0) ^ (b < 0), (b-a).abs(), 1.)
    crossing = peak.square() * (peak / span)
    return torch.where(both, polynomial, crossing) * (1/3)


def corrected_features(a, b):
    midpoint = ((a+b)*.5).relu().square()
    excess = path_integral(a, b) - midpoint
    return b.relu().square() + excess


def path_ffn(mlp, q0, q1):
    a = mlp.c_fc(q0).float()
    b = mlp.c_fc(q1).float()
    return mlp.c_proj(corrected_features(a, b).to(q0.dtype))
