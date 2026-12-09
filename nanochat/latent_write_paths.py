"""Filter correlated binary residual writes along depth, using one shared branch evaluation."""
import math

import torch


def initial_state(x, groups):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    probability = torch.full((*x.shape[:-1], groups, 1), .5, dtype=dtype, device=x.device)
    return x, torch.zeros_like(x), probability


def likelihood_ratio(branch_input, controls):
    dtype = torch.float64 if branch_input.dtype == torch.float64 else torch.float32
    features = branch_input.unflatten(-1, (controls.size(0), -1)).to(dtype)
    weights = controls.to(dtype)
    score = (features * weights[..., :-1]).sum(-1, keepdim=True) / math.sqrt(features.size(-1))
    return (math.log(4) * (score + weights[..., -1:]).tanh()).exp()


def write(state, update, ratio, mode):
    mean, contrast, probability = state
    if mode == 'plain':
        return mean + update, contrast, probability
    if mode not in ('smoothed', 'online', 'independent'):
        raise ValueError(f'Unknown write-path readout {mode}')
    switch = .5 if mode == 'independent' else .125
    prior = switch + (1 - 2*switch)*probability
    posterior = prior*ratio / (1 - prior + prior*ratio)
    # Difference in predecessor acceptance probabilities given the two new states.
    carry = (1 - 2*switch)*probability*(1 - probability) / (prior*(1 - prior))
    groups = ratio.size(-2)
    def split(x):
        return x.unflatten(-1, (groups, -1)).to(ratio.dtype)
    force = split(update)
    inherited = carry*split(contrast)
    next_mean = split(mean) + (2*posterior)*force
    if mode == 'smoothed':
        next_mean = next_mean + (posterior - prior)*inherited
    next_contrast = inherited + 2*force
    return next_mean.flatten(-2).to(mean.dtype), next_contrast.flatten(-2).to(mean.dtype), posterior
