"""Residual writes with one-sublayer, four-sublayer and permanent lifetimes."""
import math

import torch


def gate_values(update, controls):
    groups = controls.shape[0]
    u = update.float().unflatten(-1, (groups, -1))
    inv_rms = torch.rsqrt(.25 + u.square().mean(-1, keepdim=True))
    scale = inv_rms / math.sqrt(u.size(-1))
    w0, w1 = controls.unbind(1)
    z0 = (u*w0[:,:-1]).sum(-1,keepdim=True)*scale + w0[:,-1:]
    z1 = (u*w1[:,:-1]).sum(-1,keepdim=True)*scale + w1[:,-1:]
    short, conditional = z0.sigmoid(), z1.sigmoid()
    return short, conditional, inv_rms


class _ExpiryParts(torch.autograd.Function):
    """Save the BF16 message and grouped scalars, then reconstruct both gate derivatives."""

    @staticmethod
    def forward(ctx, update, controls, due_two):
        short, conditional, inv_rms = gate_values(update, controls)
        u = update.float().unflatten(-1, (controls.shape[0], -1))
        ctx.save_for_backward(update,controls,short,conditional,inv_rms)
        return ((due_two.float()+(short*u).flatten(-2)).to(update.dtype),
                ((1-short)*conditional*u).flatten(-2).to(update.dtype))

    @staticmethod
    def backward(ctx, grad_short, grad_medium):
        update,controls,short,conditional,inv_rms = ctx.saved_tensors
        groups = controls.shape[0]
        def rows(x):
            return x.float().unflatten(-1, (groups,-1))
        u, p, q = rows(update), rows(grad_short), rows(grad_medium)
        scale = inv_rms / math.sqrt(u.size(-1))
        a, b = (u*p).sum(-1,keepdim=True), (u*q).sum(-1,keepdim=True)
        # a and b are the loss derivatives for the short and medium message fractions.
        ds = (a-b*conditional)*short*(1-short)
        dc = b*(1-short)*conditional*(1-conditional)
        w0,w1 = controls.unbind(1)
        t = ds*w0[:,:-1]+dc*w1[:,:-1]
        g_u = p*short+q*((1-short)*conditional)
        # Differentiate the RMS normalization of the two linear gate inputs.
        g_u = g_u + scale*(t-u*(u*t).mean(-1,keepdim=True)*inv_rms.square())
        axes = tuple(range(u.ndim-2))
        def control_grad(d):
            gw = (u*(d*scale)).sum(dim=axes)
            return torch.cat((gw,d.sum(dim=axes)),-1)
        return g_u.flatten(-2).to(update.dtype), torch.stack((control_grad(ds),control_grad(dc)),dim=1), grad_short


def write(state, update, controls):
    visible, due_next, due_two, due_three, due_four = state
    next_visible = (visible.float()+update.float()-due_next.float()).to(update.dtype)
    next_due, last_due = _ExpiryParts.apply(update,controls,due_two)
    return next_visible,next_due,due_three,due_four,last_due


def horizon_read(state, gains):
    """Reweight temporary messages by how many future reads they still have."""
    if gains is None:
        return state[0]
    visible, last_read, due_two, due_three, due_four = state
    later = due_two.float() + due_three.float() + due_four.float()
    near_gain, later_gain = (2 * gains.tanh()).unbind(0)
    return (visible.float() + near_gain * last_read.float() + later_gain * later).to(visible.dtype)


def permanent_read(state):
    visible, *pending = state
    result = visible.float()
    for message in pending:
        result = result - message.float()
    return result.to(visible.dtype)
