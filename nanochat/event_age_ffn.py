"""Use the distribution of time since a learned event to modulate an FFN."""
import math

import torch
import torch.nn.functional as F


HORIZONS = (4, 16, 64)
LOG_BASE_SURVIVAL = math.log(15/16)


def age_features(log_survival, offset, mode):
    """At t, use positions strictly before t. Uniform and reverse preserve 64-token survival."""
    prefix = F.pad(log_survival.cumsum(dim=1), (0,0,1,0))
    end = torch.arange(offset, log_survival.shape[1], device=prefix.device)
    start = (end-HORIZONS[-1]).clamp_min(0)
    at_end = prefix.index_select(1, end)
    at_start = prefix.index_select(1, start)
    span = end-start
    full = at_end-at_start
    result = []
    for horizon in HORIZONS:
        size = span.clamp_max(horizon)
        if horizon == HORIZONS[-1]:
            summed = full
        elif mode == 'uniform':
            summed = full*(size.to(prefix.dtype)/span.clamp_min(1))[None,:,None]
        elif mode == 'reverse':
            summed = prefix.index_select(1, start+size)-at_start
        else:
            summed = at_end-prefix.index_select(1, end-size)
        null = (size.to(prefix.dtype)*LOG_BASE_SURVIVAL).exp()
        result.append(summed.exp()-null[None,:,None])
    return result


def modulate(raw, gains, mode, history=None):
    """One detector per group. Its current event affects only later FFN applications."""
    groups, channels = gains.shape[1:]
    grouped = raw.unflatten(-1, (groups,channels))
    detector = grouped[...,0].to(gains.dtype)
    logits = 4*(detector/2).tanh() - math.log(15)
    events = F.logsigmoid(-logits)
    offset = 0
    if history is not None:
        offset = history.size(1)
        events = torch.cat((history, events),dim=1)
    features = age_features(events,offset,mode)
    bias = sum(f.unsqueeze(-1)*g for f,g in zip(features,gains.unbind(0)))
    return (grouped+bias).to(raw.dtype).flatten(-2), events
