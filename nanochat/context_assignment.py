"""Conditional likelihood of the observed assignment of four labels to four contexts."""
from itertools import permutations

import torch


def context_loss(hidden, targets, head_weight, permutation_indices):
    batch, length, width = hidden.shape
    if batch % 4 or targets.shape != hidden.shape[:2]:
        raise ValueError('Context assignment expects groups of four aligned sequences')
    groups = hidden.reshape(batch//4, 4, length, width).transpose(1, 2)
    labels = targets.reshape(batch//4, 4, length).transpose(1, 2)
    # Keep the ordinary readout's weight cast, output rounding and soft cap.
    candidates = head_weight.detach()[labels].to(hidden.dtype)
    raw = groups @ candidates.transpose(-2, -1)
    scores = raw.float() if raw.dtype in (torch.float16, torch.bfloat16) else raw
    capped = 15 * (scores / 15).tanh()
    return assignment_nll(capped, labels, permutation_indices)


def assignment_nll(scores, labels, permutation_indices):
    # Flatten the four score rows, then select the four edges in each matching.
    energies = scores.flatten(-2)[..., permutation_indices].sum(-1)
    identity = scores.diagonal(dim1=-2, dim2=-1).sum(-1)
    repeats = (labels.unsqueeze(-1) == labels.unsqueeze(-2)).tril().sum(-1)
    log_multiplicity = repeats.to(scores.dtype).log().sum(-1)
    return ((energies.logsumexp(-1) - identity - log_multiplicity) / 4).mean()


def permutation_table(device):
    indices = [[4*i+j for i,j in enumerate(perm)] for perm in permutations(range(4))]
    return torch.tensor(indices, dtype=torch.long, device=device)
