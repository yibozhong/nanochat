"""Apply a positionwise FFN in a reversible causal coordinate system."""
import torch
import torch.nn.functional as F

from nanochat.gpt import norm


def shear(x, gain, lag, swap=False, history=None):
    """Add the delayed source half to the target half, retaining the source unchanged."""
    left, right = x.chunk(2, dim=-1)
    source, target = (right, left) if swap else (left, right)
    window = F.pad(source, (0, 0, lag, 0)) if history is None else torch.cat((history, source), dim=1)
    delayed = window[:, :x.size(1)]
    target = torch.addcmul(target, delayed, gain)
    out = torch.cat((target, source) if swap else (source, target), dim=-1)
    return out, window[:, -lag:]


def transformed_ffn(block, hidden, cache):
    gain = block.shear_logits.tanh().to(hidden.dtype)
    lag, swap = block.shear_lag, block.shear_swap
    history = None if cache is None else cache.shear_history.get(block.attn.layer_idx)
    read_past, write_past = (None, None) if history is None else history.chunk(2, dim=-1)
    coords, read_tail = shear(hidden, gain, lag, swap, read_past)
    write = block.mlp(norm(coords))
    if block.shear_mode == 'conjugate':
        write, write_tail = shear(write, -gain, lag, swap, write_past)
    elif block.shear_mode == 'same_sign':
        write, write_tail = shear(write, gain, lag, swap, write_past)
    elif block.shear_mode == 'read_only':
        if cache is not None:
            _, write_tail = shear(write, gain, lag, swap, write_past)
    else:
        raise ValueError(f'Unknown shear mode {block.shear_mode}')
    if cache is not None:
        cache.shear_history[block.attn.layer_idx] = torch.cat((read_tail, write_tail), -1).detach()
    return hidden + write
