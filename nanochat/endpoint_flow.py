"""Deterministic residual flow with a running endpoint estimate at each token."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class EndpointFlow(nn.Module):
    """Scalar controls in attention, FFN order. Only the NTP loss trains them."""

    def __init__(self, depth):
        super().__init__()
        sites = 2 * depth
        self.alpha = nn.Parameter(torch.ones(sites))
        self.raw_k = nn.Parameter(torch.full((sites - 1,), math.log(math.expm1(1.))))
        # R includes the current site. R=1 always lands on p, so omit its k.
        remaining = torch.arange(sites, 1, -1, dtype=torch.float32)
        self.register_buffer('log_remaining', torch.log1p(-remaining.reciprocal()), persistent=False)

    def forward(self):
        fraction = -torch.expm1(F.softplus(self.raw_k) * self.log_remaining)
        fraction = torch.cat((fraction, fraction.new_ones(1)))
        return torch.stack((self.alpha, fraction), dim=-1).view(-1, 2, 2)

    @torch.no_grad()
    def coefficients(self):
        return dict(alpha=self.alpha.tolist(), k=F.softplus(self.raw_k).tolist(),
                    fraction=self().reshape(-1, 2)[:, 1].tolist())


def write(h, p, update, controls):
    """Move the endpoint on the RMS sphere, then move h a fraction of the gap."""
    alpha, fraction = controls.unbind()
    proposal = p.float() + alpha * update.float()
    endpoint = F.rms_norm(proposal, (proposal.size(-1),))
    position = torch.lerp(h.float(), endpoint, fraction)
    return position.to(h.dtype), endpoint.to(p.dtype)
