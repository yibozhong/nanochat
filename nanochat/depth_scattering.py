"""A lossless lattice section between each residual branch and its destination."""
import torch


def write(h, reserve, force, normalized, controls, mode='scatter'):
    groups = controls.size(0)
    group_width = h.size(-1) // groups
    dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    z = normalized.unflatten(-1, (groups, group_width)).to(dtype)
    score = (z * controls[:, :-1]).sum(-1) * group_width**-.5 + controls[:, -1]
    u = .5 + score.tanh().unsqueeze(-1)
    square = u.square()
    denominator = 1 + square
    direct = (1 - square) / denominator
    cross = 2*u / denominator
    f = force.unflatten(-1, (groups, group_width)).to(dtype)
    old = reserve.unflatten(-1, (groups, group_width)).to(dtype)
    if mode == 'scatter':
        emitted = direct*f + cross*old
        pending = cross*f - direct*old
    elif mode == 'rotation':
        emitted = direct*f - cross*old
        pending = cross*f + direct*old
    elif mode == 'cut':
        emitted = direct*f
        pending = torch.zeros_like(old)
    else:
        raise ValueError(f'Unknown depth scattering mode: {mode}')
    h_next = (h.to(dtype) + emitted.reshape_as(h)).to(h.dtype)
    return h_next, pending.reshape_as(reserve).to(reserve.dtype)
