"""Read past depth writes by the marginal of an ordered pair of sources."""
import math
import torch


def initial_state(x, groups):
    # The embedding is a unit-weight source at role zero.
    zero = torch.zeros_like(x)
    scalar = torch.zeros((*x.shape[:-1], groups, 1), device=x.device, dtype=torch.float32)
    return x, x, zero, zero, torch.ones_like(scalar), scalar, scalar


def source_metadata(update, controls):
    groups = controls.shape[1]
    dtype = torch.float64 if update.dtype == torch.float64 else torch.float32
    f = update.unflatten(-1, (groups, -1)).to(dtype)
    normed = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 0.05**2)
    score, role = controls.to(dtype).unbind(0)
    def project(w):
        return (normed*w[..., :-1]).sum(-1, keepdim=True)/math.sqrt(f.size(-1)) + w[..., -1:]
    return (math.log(4)*project(score).tanh()).exp(), project(role).tanh()


def add_source(state, update, weight, role, count, mode):
    _, m0, m1, m2, mass, first, second = state
    groups = weight.size(-2)
    if mode == 'plain':
        h = state[0] + update
        return h, m0, m1, m2, mass, first, second
    def split(x):
        return x.unflatten(-1, (groups, -1)).to(weight.dtype)
    f = split(update)
    wr = weight*role
    wr2 = wr*role
    mass, first, second = mass+weight, first+wr, second+wr2
    m0 = (split(m0)+weight*f).to(update.dtype)
    m1 = (split(m1)+wr*f).to(update.dtype)
    m2 = (split(m2)+wr2*f).to(update.dtype)
    mu, raw_second = first/mass, second/mass
    variance = (raw_second-mu.square()).clamp_min(0)
    if mode == 'quality':
        h = count*m0.to(weight.dtype)/mass
    else:
        # k(i,j)=base+sign*(r_i-r_j)^2. All probabilities stay positive.
        if mode == 'complementary':
            base, sign = 0.25, 1
        elif mode == 'similar':
            base, sign = 4.25, -1
        else:
            raise ValueError(f'Unknown pair-read mode {mode}')
        moment = raw_second*m0.to(weight.dtype) + m2.to(weight.dtype) - 2*mu*m1.to(weight.dtype)
        h = count*(base*m0.to(weight.dtype)+sign*moment)/(mass*(base+sign*2*variance))
    return (h.flatten(-2).to(update.dtype), m0.flatten(-2), m1.flatten(-2), m2.flatten(-2),
            mass, first, second)
