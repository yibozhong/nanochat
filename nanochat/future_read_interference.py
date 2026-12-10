"""Apply the least change to pending block inputs that meets a writer's request."""
import torch
from torch.nn import functional as F


def addresses(embedding, weights):
    dtype = torch.float64 if embedding.dtype == torch.float64 else torch.float32
    logits = F.linear(embedding.to(dtype), weights.flatten(0, 1).to(dtype))
    return logits.to(dtype).unflatten(-1, (-1, 3)).tanh()


def requests(read, controls):
    dtype = torch.float64 if read.dtype == torch.float64 else torch.float32
    x = read.to(dtype)
    x = x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    logits = F.linear(x, controls[..., :-1].to(dtype), controls[..., -1].to(dtype)).to(dtype)
    tilt, gain = logits.tanh().split((3, 1), dim=-1)
    return .3 * tilt, gain


def advance(state, attn, mlp, current_code, future_codes, controls, mode, fused=False):
    read, common, z0, z1, z2 = state
    if mode == 'plain':
        base = (common + attn) + mlp
        return base, base, z0, z1, z2
    tilt, gain = requests(read, controls)
    dtype = tilt.dtype
    p = 1. + (future_codes * tilt.unsqueeze(-2)).sum(-1)
    mass = p.sum(-1, keepdim=True)
    mean_code = (p.unsqueeze(-1) * future_codes).sum(-2) / mass
    scale = mass / p.square().sum(-1, keepdim=True)
    if fused and mode == 'projected' and read.is_cuda and read.dtype == torch.bfloat16:
        from nanochat.prospective_write_triton import ProspectiveWrite
        packed = torch.cat((gain, current_code - mean_code, scale, tilt, future_codes[..., 0, :]), dim=-1)
        return ProspectiveWrite.apply(common, attn, mlp, z0, z1, z2, packed)
    base = (common + attn) + mlp
    d = gain * (attn.to(dtype) + mlp.to(dtype))
    if mode != 'local':
        delta = current_code - mean_code
        d = d + delta[..., :1] * z0 + delta[..., 1:2] * z1 + delta[..., 2:] * z2
    if mode == 'uniform':
        common = (base.to(dtype) + d).to(base.dtype)
    elif mode in ('projected', 'local'):
        offset = scale * d
        common = (base.to(dtype) + offset).to(base.dtype)
        z0 = (z0 + tilt[..., :1] * offset).to(base.dtype)
        z1 = (z1 + tilt[..., 1:2] * offset).to(base.dtype)
        z2 = (z2 + tilt[..., 2:] * offset).to(base.dtype)
    else:
        raise ValueError(f'Unknown future-read update {mode}')
    next_code = future_codes[..., 0, :]
    read = (common.to(dtype) + next_code[..., :1]*z0 + next_code[..., 1:2]*z1 + next_code[..., 2:]*z2).to(base.dtype)
    return read, common, z0, z1, z2
