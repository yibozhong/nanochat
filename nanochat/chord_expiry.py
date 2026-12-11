"""Temporary sublayer messages alongside the persistent Chord position and velocity."""
import torch
from torch.nn import functional as F

from nanochat.writer_expiry import gate_values


def message_read(query, queue, gains):
    near, two, three, four = queue
    last_gain, later_gain = (1 + 2 * gains.tanh()).unbind(0)
    mixed = query.float() + last_gain * near.float() + later_gain * (two.float() + three.float() + four.float())
    return F.rms_norm(mixed, (query.size(-1),), eps=torch.finfo(torch.float32).eps).to(query.dtype)


def split_write(force, route, due_two, tau):
    short, conditional, _ = gate_values(force, route)
    grouped = force.float().unflatten(-1, (route.size(0), -1))
    medium = (1 - short) * conditional
    permanent = (1 - short) * (1 - conditional)
    inv_rms = torch.rsqrt(force.float().square().mean(-1, keepdim=True) + tau**2)
    direction = (permanent * grouped).flatten(-2) * inv_rms
    near = due_two.float() + (short * grouped).flatten(-2)
    return direction, near.to(force.dtype), (medium * grouped).flatten(-2).to(force.dtype)


def bypass_read(query, queue, gains):
    short, newest, age_two, age_three, oldest = queue
    one, four = effective_gains(gains).unbind(0)
    live_four = (newest.float() + age_two.float()) + (age_three.float() + oldest.float())
    return (query.float() + one * short.float() + four * live_four).to(query.dtype)


def effective_gains(gains):
    return 2 * gains.tanh()


def bypass_parts(force, route):
    short, conditional, _ = gate_values(force, route)
    grouped = force.float().unflatten(-1, (route.size(0), -1))
    medium = (1 - short) * conditional
    return (short * grouped).flatten(-2).to(force.dtype), (medium * grouped).flatten(-2).to(force.dtype)


def expiry_block(block, h, v, queue, cos, sin, kv_cache=None, *, route, gains, read, split, bypass=False):
    for j, site in enumerate((block.attn_residual, block.mlp_residual)):
        q, control = site.read(h, v)
        if gains[j] is not None:
            q = read(q, queue, gains[j])
        if j == 0:
            attention = block.compiled_attention if kv_cache is None else None
            force = (attention or block.attn)(q, None, (cos, sin), (-1, 0), kv_cache)
        else:
            force = (block.compiled_mlp or block.mlp)(q)
        if bypass:
            h, v = site.write(h, v, force, control)
            if not site.terminal:
                one, four = split(force, route[j])
                queue = (one, four, *queue[1:4])
        else:
            direction, near, last = split(force, route[j], queue[1], site.soft_tau)
            h, v = site.write(h, v, direction, control, prenormalized=True)
            queue = (near, queue[2], queue[3], last)
    return h, v, queue
