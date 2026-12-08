"""Residual writes with one-sublayer, four-sublayer and permanent lifetimes."""
import math

import torch


def write(state, update, controls):
    visible, due_next, due_two, due_three, due_four = state
    groups = controls.shape[0]
    message = update.float().unflatten(-1, (groups, -1))
    unit_scale = torch.rsqrt(.25 + message.square().mean(dim=-1, keepdim=True))
    normalized = message * (unit_scale / math.sqrt(message.size(-1)))
    weights, bias = controls[..., :-1], controls[..., -1]
    short = ((normalized*weights[:,0]).sum(-1) + bias[:,0]).sigmoid().unsqueeze(-1)
    medium = ((normalized*weights[:,1]).sum(-1) + bias[:,1]).sigmoid().unsqueeze(-1)
    next_visible = (visible.float() + update.float() - due_next.float()).to(update.dtype)
    short_message = (message*short).flatten(-2)
    medium_message = (message*((1 - short)*medium)).flatten(-2).to(update.dtype)
    # A new write is visible on the next read. Its pieces expire immediately
    # after one and four reads, alongside any old pieces due at those boundaries.
    return next_visible, (due_two.float()+short_message).to(update.dtype), due_three, due_four, medium_message


def permanent_read(state):
    visible, *pending = state
    result = visible.float()
    for message in pending:
        result = result - message.float()
    return result.to(visible.dtype)
