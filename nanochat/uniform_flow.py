"""Spread every branch update equally across its remaining residual steps."""
import torch


def schedule(depth):
    # Attention and FFN have their own steps. The last write is immediate.
    return torch.arange(2*depth, 0, -1, dtype=torch.float32).reciprocal().view(depth, 2)


def write(h, velocity, update, inverse_steps):
    """Update the mean velocity, then advance once. Round only the outputs."""
    u = velocity.float() + update.float() * inverse_steps
    return (h.float() + u).to(h.dtype), u.to(velocity.dtype)
