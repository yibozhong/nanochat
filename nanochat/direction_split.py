"""Direction-selective splitting of the outstanding residual displacement."""
import torch


def write(h, remaining, update, keep):
    """Keep (R-1)/R of the outstanding displacement plus the aligned write.

    The end of the interval is h + remaining + update, even for a signed
    correction. All states are rounded only after computing the new split.
    """
    r, f = remaining.float(), update.float()
    gap = r + f
    energy = (gap.square() + f.square()).mean(-1, keepdim=True)
    coeff = (gap * f).mean(-1, keepdim=True) / (energy + 0.05**2)
    carry = keep * (r + coeff * gap)
    return (h.float() + (gap - carry)).to(h.dtype), carry.to(remaining.dtype)


def schedule(depth):
    remaining = torch.arange(2*depth, 0, -1, dtype=torch.float32)
    return (1. - remaining.reciprocal()).reshape(depth, 2)
