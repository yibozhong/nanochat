"""Inject the attention-weighted signed polygon area on each source-to-reader span."""
import torch


def accumulation_type(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def encode_values(v, logits, mode, cache=None, layer=0):
    a, b, c, d = v.chunk(4, dim=-1)
    dtype = accumulation_type(v)
    a, b = a.to(dtype), b.to(dtype)
    gain = logits.to(dtype).tanh() / 32
    if mode == 'endpoints':
        return v, (a, b, None, gain)
    if mode == 'reverse':
        gain = -gain
    elif mode != 'polygon':
        raise ValueError(f'Unknown interval area mode {mode}')

    history = None if cache is None else cache.interval_area_history.get(layer)
    if history is None:
        # The first real point has no incoming edge.
        previous_a, previous_b = a[:, :1], b[:, :1]
    else:
        previous_a, previous_b, offset = history.unsqueeze(1).chunk(3, -1)
    lag_a = torch.cat((previous_a, a[:, :-1]), dim=1)
    lag_b = torch.cat((previous_b, b[:, :-1]), dim=1)
    prefix = ((lag_a * b - lag_b * a) * 0.5).cumsum(dim=1)
    if history is not None:
        prefix = prefix + offset
    if cache is not None:
        cache.interval_area_history[layer] = torch.cat((a[:, -1], b[:, -1], prefix[:, -1]), dim=-1).detach()
    encoded = torch.cat((a.to(v.dtype), b.to(v.dtype), (c - gain * prefix).to(v.dtype), d), dim=-1)
    return encoded, (a, b, prefix, gain)


def decode_values(y, state):
    a, b, prefix, gain = state
    mean_a, mean_b, c, d = y.chunk(4, dim=-1)
    closing_edge = 0.5 * (a * mean_b - b * mean_a)
    correction = closing_edge if prefix is None else prefix + closing_edge
    return torch.cat((mean_a, mean_b, (c + gain * correction).to(y.dtype), d), dim=-1)
