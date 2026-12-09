"""The Bregman remainder of a squared rectifier on adjacent token positions."""
import torch
from torch.nn import functional as F


def innovation(previous, current):
    # Nonnegative form of phi(b) - phi(a) - phi'(a) * (b-a).
    # The negative part of b accounts for a feature switching off.
    a = F.relu(previous)
    b = F.relu(current)
    return (b - a).square() + 2 * a * F.relu(-current)


def responses(z, previous, mode):
    level, event = z.chunk(2, dim=-1)
    left = torch.zeros_like(event[:, :1]) if previous is None else previous
    before = torch.cat((left, event[:, :-1]), dim=1)
    dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    a, b = before.to(dtype), event.to(dtype)
    if mode == 'innovation':
        value = innovation(a, b)
    elif mode == 'reverse':
        value = innovation(b, a)
    elif mode == 'difference':
        value = F.relu(b-a).square()
    else:
        raise ValueError(f'Unknown feature innovation mode {mode!r}')
    return torch.cat((F.relu(level).square(), value.to(z.dtype)), dim=-1)


def update(mlp, normalized, cache, layer_index, mode):
    z = mlp.c_fc(normalized)
    previous = None if cache is None else cache.feature_history.get(layer_index)
    activated = responses(z, previous, mode)
    if cache is not None:
        # A view would retain the storage of the entire prefill chunk.
        cache.feature_history[layer_index] = z[:, -1:, z.size(-1)//2:].detach().clone()
    return mlp.c_proj(activated)
