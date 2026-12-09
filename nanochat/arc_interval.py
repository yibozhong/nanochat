"""Read a contiguous portion of each token's residual path, indexed by distance."""
import math

import torch


def initial_state(embedding, groups):
    shape = (*embedding.shape[:-1], groups)
    start = embedding.new_zeros(shape, dtype=torch.float32)
    return embedding, (embedding,), (start,)


def bounds(endpoint, controls):
    groups = controls.size(0)
    features = endpoint.float().unflatten(-1, (groups, -1))
    scale = torch.rsqrt(features.square().mean(-1, keepdim=True) + 1e-6)
    key = features * scale
    scores = (key.unsqueeze(-2) * controls[..., :-1]).sum(-1) / math.sqrt(key.size(-1))
    width_score, location_score = (scores + controls[..., -1]).unbind(-1)
    width = 0.25 + 0.75 * width_score.sigmoid()
    left = (1 - width) * location_score.sigmoid()
    return left, width


def overlap_read(vertices, distances, left, width):
    """Integrate path displacement over [left, left+width] in normalized arc length."""
    groups = left.size(-1)
    total = distances[-1]
    lo = left * total
    hi = (left + width) * total
    # A segment's coefficient is the fraction of that segment inside the band.
    # Adjacent coefficients telescope, so no stack of vector-valued states is needed.
    mixed = torch.zeros_like(vertices[0].float().unflatten(-1, (groups, -1)))
    previous = torch.zeros_like(total)
    for vertex, start, end in zip(vertices[:-1], distances[:-1], distances[1:]):
        length = end - start
        overlap = (torch.minimum(end, hi) - torch.maximum(start, lo)).clamp_min(0)
        covered = overlap / torch.where(length > 0, length, 1.)
        point = vertex.float().unflatten(-1, (groups, -1))
        mixed = mixed + (previous - covered).unsqueeze(-1) * point
        previous = covered
    raw = vertices[-1].float().unflatten(-1, (groups, -1))
    first = vertices[0].float().unflatten(-1, (groups, -1))
    selected = first + (mixed + previous.unsqueeze(-1)*raw) / width.unsqueeze(-1)
    return torch.where((total > 0).unsqueeze(-1), selected, raw).flatten(-2).to(vertices[-1].dtype)



def read(vertices, distances, left, width):
    if vertices[0].is_cuda:
        from nanochat.arc_interval_kernels import IntervalRead
        return IntervalRead.apply(left, width, *vertices, *distances)
    return overlap_read(vertices, distances, left, width)


def advance(state, update, controls):
    _, vertices, distances = state
    old = vertices[-1]
    raw = old + update
    groups = distances[-1].size(-1)
    displacement = (raw.float() - old.float()).unflatten(-1, (groups, -1))
    length = torch.linalg.vector_norm(displacement, dim=-1) / math.sqrt(displacement.size(-1))
    distances = (*distances, distances[-1] + length)
    vertices = (*vertices, raw)
    # A single straight segment yields its endpoint for every interval.
    if controls is None:
        return raw, vertices, distances
    left, width = bounds(raw, controls)
    return read(vertices, distances, left, width), vertices, distances
