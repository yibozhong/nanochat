"""Carry the portion of earlier residual writes still available for a separate read."""
import math

import torch

GROUP_WIDTH = 8


def initial_state(embedding):
    return embedding, embedding, torch.zeros_like(embedding)


def reference_advance(state, update, direction, gates):
    _, old_total, old_pending = state
    total = old_total + update
    pool = old_pending.float() + update.float()
    groups = direction.size(0)
    t = total.float().unflatten(-1, (groups, GROUP_WIDTH))
    u = pool.unflatten(-1, (groups, GROUP_WIDTH))
    key = t * torch.rsqrt(t.square().mean(-1, keepdim=True)+1.e-6)
    offset, gain = direction.unbind(-2)
    q = offset + gain*key
    scores = (key.unsqueeze(-2)*gates[..., :-1]).sum(-1)/math.sqrt(GROUP_WIDTH) + gates[..., -1]
    keep_logit, read_logit = scores.unbind(-1)
    keep, read = keep_logit.sigmoid(), read_logit.tanh()
    # Retain the part not admitted by this receiver. The .05 RMS floor makes
    # a zero query well defined and bounds this map's operator norm by keep.
    along = (q*u).mean(-1, keepdim=True)/(q.square().mean(-1, keepdim=True)+.0025)
    pending = (keep.unsqueeze(-1)*(u-q*along)).to(total.dtype)
    visible = (t+read.unsqueeze(-1)*pending.float()).to(total.dtype)
    return visible.flatten(-2), total, pending.flatten(-2)


def advance(state, update, direction, gates):
    if update.is_cuda:
        from nanochat.admission_kernels import Admission
        return Admission.apply(state[1], state[2], update, direction, gates)
    return reference_advance(state, update, direction, gates)
