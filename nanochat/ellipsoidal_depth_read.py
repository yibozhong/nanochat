"""Read a support point of the ellipsoid of permissible residual coefficient changes."""
import torch


def pairs(value):
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    return value.unflatten(-1, (-1, 2)).to(dtype)


def second_moment(vector):
    x, y = vector.unbind(-1)
    return torch.stack((x.square(), x*y, y.square()), dim=-2)


def initial_state(embedding, mode):
    history = (embedding,) if mode in ('per_source', 'matched', 'lexical') else ()
    return embedding, embedding, second_moment(pairs(embedding)), history


def query_vector(total, controls):
    normalized = total*(total.square().mean((-2, -1), keepdim=True) + 1e-5).rsqrt()
    w = controls.to(total.dtype)
    return (normalized.unsqueeze(-2)*w[..., :2]).sum(-1) + w[..., 2]


def write(state, update, controls, radius, mode, fused=False):
    _, mean, moment, history = state
    if fused and mode == 'joint' and mean.is_cuda and mean.dtype == update.dtype == torch.bfloat16:
        from nanochat.ellipsoid_triton import PairWrite
        out, total, moment = PairWrite.apply(mean, update, moment, controls, radius)
        return out, total, moment, history
    mean = mean + update
    if mode == 'plain':
        return mean, mean, moment, history
    moment = moment + second_moment(pairs(update))
    total = pairs(mean)
    query = query_vector(total, controls)
    x, y = query.unbind(-1)
    xx, xy, yy = moment.unbind(-2)
    cq = torch.stack((xx*x + xy*y, xy*x + yy*y), -1)
    energy = (cq*query).sum(-1, keepdim=True).clamp_min(0)
    shift = cq*(radius*(1+energy).rsqrt())
    if mode in ('per_source', 'matched', 'lexical'):
        # These fixed-weight interventions run only in eager evaluation.
        if mode != 'lexical':
            history = history + (update,)
        separate = torch.zeros_like(total)
        for previous in history:
            vector = pairs(previous)
            dot = (vector*query).sum(-1, keepdim=True)
            separate = separate + (radius*dot*(1+dot.square()).rsqrt())*vector
        if mode == 'matched':
            scale = shift.norm(dim=-1, keepdim=True)/separate.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            separate = separate*scale
        shift = separate
    elif mode != 'joint':
        raise ValueError(f'Unknown ellipsoid read mode {mode}')
    readout = (total+shift).flatten(-2).to(mean.dtype)
    return readout, mean, moment, history
