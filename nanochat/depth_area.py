"""Read the ordered area swept by residual writes in four-channel feature groups."""

import torch


def initial_state(x):
    grouped = x.unflatten(-1, (-1, 4))
    area = x.new_zeros((*grouped.shape[:-1], 6))
    energy = grouped.float().square().mean(-1, keepdim=True)
    return x, x, area, energy


def write(state, update, controls):
    """Append one displacement, then read the endpoint and its oriented area."""
    _, endpoint, old_area, energy = state
    p = endpoint.unflatten(-1, (-1, 4)).float()
    u = update.unflatten(-1, (-1, 4)).float()
    p0, p1, p2, p3 = p.unbind(-1)
    u0, u1, u2, u3 = u.unbind(-1)
    wedge = torch.stack((
        p0*u1-p1*u0, p0*u2-p2*u0, p0*u3-p3*u0,
        p1*u2-p2*u1, p1*u3-p3*u1, p2*u3-p3*u2,
    ), dim=-1)
    area = (old_area.float() + 0.5*wedge).to(old_area.dtype)
    endpoint = (p + u).to(endpoint.dtype).flatten(-2)
    energy = energy + u.square().mean(-1, keepdim=True)

    # A query contracts a skew matrix. The energy denominator restores units
    # of an activation and keeps near-zero paths well conditioned.
    p = endpoint.unflatten(-1, (-1, 4)).float()
    direction = p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.0025)
    offset, gain = controls.unbind(0)
    q0, q1, q2, q3 = (offset + gain*direction).unbind(-1)
    a01, a02, a03, a12, a13, a23 = area.float().unbind(-1)
    turn = torch.stack((
        -a01*q1-a02*q2-a03*q3,
         a01*q0-a12*q2-a13*q3,
         a02*q0+a12*q1-a23*q3,
         a03*q0+a13*q1+a23*q2,
    ), dim=-1)
    read = p + 0.5*turn*torch.rsqrt(energy + 0.0025)
    return read.to(update.dtype).flatten(-2), endpoint, area, energy
