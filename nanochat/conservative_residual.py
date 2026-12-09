"""Read a signed feature as the difference of two locally exchangeable masses."""
import torch


def initial_state(h):
    # Splitting total and difference recovers strictly positive masses and
    # preserves the ordinary input exactly when the branch proposals are zero.
    total = 1 + 0.5 * h.float().square()
    return h, total.to(h.dtype)


def cyclic_indices(width, shift, device=None):
    channels = torch.arange(width, device=device)
    return torch.stack(((channels + shift) % width, (channels - shift) % width))


class _Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(-1, index)

    @staticmethod
    def backward(ctx, gradient):
        # Each index occurs once. The adjoint is another gather.
        inverse, = ctx.saved_tensors
        return gradient.index_select(-1, inverse), None, None


def exchange(state, proposal, indices=None):
    h, total = state
    t = total.float()
    x = h.float()
    bias = 0.95 * proposal.float().tanh()
    if indices is None:
        # Log-odds tilt of the two masses at the same feature.
        dx = (t - x) * (t + x) * bias / (t + x * bias).clamp_min(1e-12)
        return (x + dx).to(h.dtype), total

    # Feature i's positive reservoir pairs with the negative one at i+shift.
    # p and n are twice the physical masses; delta is the actual transfer.
    p = t + x
    index, inverse = indices.unbind()
    n = _Permute.apply(t - x, index, inverse)
    delta = p * n * bias / (p + n + (p - n) * bias).clamp_min(1e-12)
    incoming = _Permute.apply(delta, inverse, index)
    return (x + (delta + incoming)).to(h.dtype), (t + (delta - incoming)).to(total.dtype)


def repair_parent(source):
    """Reconstruct the only allowed prior manifest for this numerical repair."""
    assert source['recipe'] == 'vanilla_conservative_residual' and source['mass_state_dtype'] == 'float32'
    prior = dict(source)
    record = prior.pop('mass_precision_repair')
    assert set(record) == {'previous_commit', 'step'} and 0 < record['step'] < source['steps']
    assert record['previous_commit'] != source['commit']
    prior.pop('mass_state_dtype')
    prior['commit'] = record['previous_commit']
    return prior
