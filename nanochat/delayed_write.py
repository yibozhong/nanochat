"""Deliver part of each source FFN write to a future position within the row."""

import torch
from torch.nn import functional as F


def distribute_write(write, source, controls, mode='source', pending=None, layer=0):
    groups = controls.shape[0]
    logits = controls[:, -1]
    if mode == 'source':
        coordinates = source.unflatten(-1, (groups, -1)).to(controls.dtype)
        logits = logits + (coordinates * controls[:, :-1]).sum(-1)
    elif mode != 'fixed':
        raise ValueError(f'Unknown delayed-write routing mode: {mode}')
    fraction = logits.sigmoid().unsqueeze(-1)
    grouped = write.unflatten(-1, (groups, -1))
    outgoing = (grouped * fraction).flatten(-2).to(write.dtype)
    arrivals = []
    for delay, part in zip((1, 4), outgoing.chunk(2, dim=-1)):
        key = (layer, delay)
        if pending is None or key not in pending:
            scheduled = F.pad(part, (0, 0, delay, 0))
        else:
            scheduled = torch.cat((pending[key], part), dim=1)
        arrivals.append(scheduled[:, :write.size(1)])
        if pending is not None:
            pending[key] = scheduled[:, -delay:].detach().clone()
    return (write - outgoing) + torch.cat(arrivals, dim=-1)
