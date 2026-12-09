"""Normalize each key against queries issued before the key existed."""
import math
import torch

LAGS = (1, 2, 4, 8)


def calibrate_keys(q, k, mode='discount', history=None, *, save_history=False):
    width = q.size(-1)
    content = q[..., :-1]
    key_content = k[..., :-1]
    # Missing questions, including the four at the start of a sequence, are null.
    if history is None:
        history = content.new_zeros(q.size(0), LAGS[-1], q.size(2), width - 1)
    queries = torch.cat((history, content), dim=1)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    keys = key_content.to(dtype)
    if mode == 'neutral':
        bias = torch.zeros_like(k[..., -1:])
    elif mode in ('discount', 'reward'):
        total = torch.ones_like(keys[..., :1])
        for lag in LAGS:
            start = LAGS[-1] - lag
            probe = queries[:, start:start+q.size(1)].to(dtype)
            score = (probe * keys).sum(-1, keepdim=True) / math.sqrt(width)
            total = total + score.exp()
        log_mean = total.log() - math.log(1 + len(LAGS))
        bias = log_mean * (-math.sqrt(width) if mode == 'discount' else math.sqrt(width))
    else:
        raise ValueError(f'Unknown key normalization mode: {mode}')
    query = torch.cat((content, torch.ones_like(q[..., -1:])), dim=-1)
    key = torch.cat((key_content, bias.to(k.dtype)), dim=-1)
    tail = queries[:, -LAGS[-1]:].detach().clone() if save_history else None
    return query, key, tail
