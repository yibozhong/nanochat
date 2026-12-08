"""Streaming affine ridge regression over each token's residual writes."""
import math

import torch
from torch import nn


def lexical_prior(embedding, slope, groups):
    # Two virtual observations at -1 and +1 with values (embedding ± slope)/2.
    shape = (*embedding.shape[:-1], groups, 1)
    k_sum = torch.zeros(shape, device=embedding.device, dtype=torch.float32)
    return embedding, slope, k_sum, torch.full_like(k_sum, 2.)


def score(x, weight):
    """Bound the derivative near a zero-initialized residual update."""
    grouped = x.float().unflatten(-1, weight.shape)
    scale = torch.rsqrt(grouped.square().mean(-1, keepdim=True) + .25)
    return (grouped * weight).sum(-1, keepdim=True) * (scale / math.sqrt(weight.size(1)))


class DepthRead(nn.Module):
    def __init__(self, width, groups, count):
        super().__init__()
        self.group_width = width//groups
        self.register_buffer('inv_count', torch.tensor(1./count), persistent=False)

    def forward(self, state, controls, *, return_slope=False, observation=None):
        weight = controls[:, :self.group_width]
        bias = controls[:, self.group_width:self.group_width+1]
        total, moment, k_sum, k2_sum = state
        mean = k_sum*self.inv_count
        variance = k2_sum*self.inv_count - mean.square()
        offset = torch.tanh(score(total, weight) + bias)
        base = total.float().unflatten(-1, weight.shape)
        centered = moment.float().view_as(base) - mean*base
        if observation is not None:
            # The lexical observation constrains the fitted line at mean + 1.
            # In centered coordinates its design row is [1, 1]. Apply the
            # rank-one update to the intercept and slope of the parent fit.
            precision = variance + .25
            slope = centered / precision
            innovation = observation.float().view_as(base) - slope
            adjustment = innovation / (1 + 2*precision)
            slope = slope + adjustment
            intercept = base + precision * adjustment
            read = (intercept + offset * slope).flatten(-2).to(total.dtype)
            return (read, slope.flatten(-2)) if return_slope else read
        read = (base + offset * centered / (variance + .25)).flatten(-2).to(total.dtype)
        if return_slope:
            slope = (centered / (variance + .25)).flatten(-2)
            return read, slope
        return read


class DepthSite(nn.Module):
    def __init__(self, width, groups, index, sites):
        super().__init__()
        self.read = DepthRead(width, groups, count=index+2)
        self.group_width = width//groups
        self.register_buffer('anchor', torch.tensor(.75*(2*(index+1)/sites - 1)), persistent=False)

    def write(self, state, update, controls):
        key_weight = controls[:, self.group_width+1:]
        total, moment, k_sum, k2_sum = state
        key = self.anchor + .25 * torch.tanh(score(update, key_weight))
        u = update.float().unflatten(-1, key_weight.shape)
        next_moment = (moment.float().view_as(u) + key*u).flatten(-2).to(moment.dtype)
        return total + update, next_moment, k_sum + key, k2_sum + key.square()
