"""A bounded stop operator on each coordinate's ordered residual writes."""
import math

import torch


def yield_radius(log_radius):
    return 0.5 * (math.log(4) * log_radius.tanh()).exp()


def advance(state, update, radius, gain, mode='history'):
    _, total, memory = state
    total = total + update
    if mode == 'plain':
        return total, total, memory
    dtype = torch.float64 if update.dtype == torch.float64 else torch.float32
    f = update.to(dtype)
    if mode == 'history':
        new_memory = (memory.to(dtype) + f).clamp(-radius, radius)
        observed = new_memory
    elif mode == 'endpoint':
        new_memory = memory.to(dtype) + f
        observed = new_memory.clamp(-radius, radius)
    elif mode == 'recent':
        new_memory = f.clamp(-radius, radius)
        observed = new_memory
    else:
        raise ValueError(f'Unknown hysteresis read {mode!r}')
    # Read the stored activation, including its BF16 rounding.
    new_memory = new_memory.to(update.dtype)
    observed = observed.to(update.dtype).to(dtype)
    read = total.to(dtype) + gain.tanh() * observed
    return read.to(update.dtype), total, new_memory
