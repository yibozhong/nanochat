"""Carry a period-two observation between consecutive blocks of a causal LM."""

import torch


def working_precision(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def centered_remainder(x):
    return x - 2 * torch.floor(0.5 * x + 0.5)


def encode(source):
    return centered_remainder(working_precision(source)).to(source.dtype)


def read(query, message, mode='decode'):
    if message is None or mode == 'cut':
        return query
    if mode == 'literal':
        return message
    if mode == 'shift_reader':
        reference = query.roll(1, dims=-1)
    elif mode == 'decode':
        reference = query
    else:
        raise ValueError(f'Unknown depth-remainder read mode {mode}')
    # At the ambiguous midpoint the two lifts have equal weight. Their mean
    # correction is zero and its first derivative matches across the wrap.
    offset = centered_remainder(working_precision(message) - working_precision(reference))
    correction = offset * (1 - offset.square())
    return (working_precision(query) + correction).to(query.dtype)
