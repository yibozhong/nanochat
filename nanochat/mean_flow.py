"""Allocate each token's residual between this step and the remaining steps."""
import torch
from torch import nn


class MeanFlow(nn.Module):
    """One gate per nonterminal sublayer, ordered attention then FFN."""

    def __init__(self, depth, width):
        super().__init__()
        sites = 2 * depth
        self.weight = nn.Parameter(torch.zeros(sites - 1, width))
        self.bias = nn.Parameter(torch.zeros(sites - 1))
        # R includes this step. Keep R on device to share compiled block graphs.
        remaining = torch.arange(sites, 1, -1, dtype=torch.float32)
        self.register_buffer('inv_remaining', remaining.reciprocal(), persistent=False)

    def forward(self):
        gates = zip(self.weight.unbind(), self.bias.unbind(), self.inv_remaining.unbind())
        return (*gates, None)


def write(h, u, q, update, control):
    """Preserve h_next + (R-1) u_next = h + R u + update before state rounding.

    q is the very same pre-normalized h used by attention or FFN. At R=1 the
    gate cancels and there is no subsequent reader of the velocity.
    """
    h32, u32, f = h.float(), u.float(), update.float()
    if control is None:
        return (h32 + u32 + f).to(h.dtype), None
    weight, bias, inv_remaining = control
    g = ((q.float() * weight).sum(-1, keepdim=True) + bias).sigmoid()
    next_u = u32 + ((1. - g) * inv_remaining) * f
    next_h = h32 + next_u + g * f
    return next_h.to(h.dtype), next_u.to(u.dtype)
