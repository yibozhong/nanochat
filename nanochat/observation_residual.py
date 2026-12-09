"""Maintain independent two-dimensional least-squares estimates across depth."""
import torch


def initial_state(x):
    width = x.shape[-1]
    # The packed entries are the two diagonal blocks and the off-diagonal
    # of A - I. The identity prior is implicit and carries no gradient.
    precision = x.new_zeros((*x.shape[:-1], 3 * (width // 2)), dtype=torch.float32)
    return x.float(), precision


def observe(state, write, isotropic=False):
    mean, precision = state
    u, v = write.float().chunk(2, dim=-1)
    uu, uv, vv = u.square(), u*v, v.square()
    weight = (1 + uu + vv).reciprocal()
    pp, pq, qq = precision.chunk(3, dim=-1)
    pp, pq, qq = pp + uu*weight, pq + uv*weight, qq + vv*weight
    if isotropic:
        # Preserve the trace of every accumulated observation.
        scale = (1 + (pp+qq)*.5).reciprocal()
        step = torch.cat((scale*u, scale*v), dim=-1)
    else:
        a, d = 1 + pp, 1 + qq
        inv_det = (a*d - pq.square()).reciprocal()
        step = torch.cat(((d*u - pq*v)*inv_det, (a*v - pq*u)*inv_det), dim=-1)
    return mean + step, torch.cat((pp, pq, qq), dim=-1)
