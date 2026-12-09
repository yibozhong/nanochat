"""Read a signed feature as the difference of two locally exchangeable masses."""
import torch


def initial_state(h):
    # Splitting total and difference recovers strictly positive masses and
    # preserves the ordinary input exactly when the branch proposals are zero.
    total = 1 + 0.5 * h.float().square()
    return h, total.to(h.dtype)


def exchange(state, proposal, shift):
    h, total = state
    t = total.float()
    x = h.float()
    bias = 0.95 * proposal.float().tanh()
    if shift == 0:
        # Log-odds tilt of the two masses at the same feature.
        dx = (t - x) * (t + x) * bias / (t + x * bias).clamp_min(1e-12)
        return (x + dx).to(h.dtype), total

    # Feature i's positive reservoir pairs with the negative one at i+shift.
    # p and n are twice the physical masses; delta is the actual transfer.
    p = t + x
    n = torch.roll(t - x, -shift, dims=-1)
    delta = p * n * bias / (p + n + (p - n) * bias).clamp_min(1e-12)
    incoming = torch.roll(delta, shift, dims=-1)
    return (x + (delta + incoming)).to(h.dtype), (t + (delta - incoming)).to(total.dtype)
