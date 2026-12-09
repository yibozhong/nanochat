"""Conjugate the feed-forward map by a frame computed from earlier input embeddings."""
import torch


GROUP_WIDTH = 8


def prefix_normals(embeddings, cache=None):
    """Return a Householder normal per group mapping the strict prefix direction to e0."""
    dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
    sums = embeddings.cumsum(1, dtype=dtype)
    carry = None if cache is None else cache.frame_sum
    if carry is None:
        carry = torch.zeros_like(sums[:, :1])
    else:
        sums = sums + carry
    if cache is not None:
        cache.frame_sum = sums[:, -1:].detach().clone()
    prefix = torch.cat((carry, sums[:, :-1]), dim=1).unflatten(-1, (-1, GROUP_WIDTH))

    size_sq = prefix.square().sum(-1, keepdim=True)
    unit = prefix * size_sq.clamp_min(1e-12).rsqrt()
    delta = torch.cat((unit[..., :1] - 1, unit[..., 1:]), dim=-1)
    delta_sq = delta.square().sum(-1, keepdim=True)
    # A zero normal represents identity for an empty prefix and an already aligned group.
    regular = (size_sq > 1e-12) & (delta_sq > 1e-12)
    return torch.where(regular, delta * delta_sq.clamp_min(1e-12).rsqrt(), 0.)


def reflect(x, normal):
    grouped = x.unflatten(-1, (-1, GROUP_WIDTH)).to(normal.dtype)
    component = (grouped * normal).sum(-1, keepdim=True)
    return (grouped - (2 * component) * normal).flatten(-2).to(x.dtype)
