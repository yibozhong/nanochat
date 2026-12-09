"""Fit within-prefix changes in successor features conditional on a word's left context."""
import torch
from torch import nn

from nanochat.gpt import Linear, norm


RANK = 32


def moments(context, outcome, valid):
    data = torch.cat((torch.ones_like(context[..., :1]), context, outcome,
                      context.square(), context*outcome), dim=-1)
    return data * valid.unsqueeze(-1)


def correction(total, query):
    count = total[..., :1]
    sx, sy, sxx, sxy = total[..., 1:].chunk(4, dim=-1)
    mean_x = sx / count.clamp_min(1)
    slope = (sxy - mean_x*sy) / (1 + (sxx - mean_x*sx).clamp_min(0))
    return torch.where(count >= 2, slope*(query-mean_x), 0.)


def previous_totals(keys, values):
    """Exclusive segmented prefix sum. Every addition stays within the same lexical history."""
    length = keys.size(1)
    ordered_keys, order = keys.sort(dim=1, stable=True)
    index = order.unsqueeze(-1).expand_as(values)
    ordered = values.gather(1, index)
    zero = torch.zeros_like(ordered[:, :1])
    same = ordered_keys[:, 1:] == ordered_keys[:, :-1]
    result = torch.cat((zero, torch.where(same.unsqueeze(-1), ordered[:, :-1], 0.)), dim=1)
    stride = 1
    while stride < length:
        same = ordered_keys[:, stride:] == ordered_keys[:, :-stride]
        tail = result[:, stride:] + torch.where(same.unsqueeze(-1), result[:, :-stride], 0.)
        result = torch.cat((result[:, :stride], tail), dim=1)
        stride *= 2
    return torch.zeros_like(result).scatter(1, index, result)


def transition_read(ids, projected, vocab_size, bos, *, last_only=False):
    context, outcome = projected.chunk(2, dim=-1)
    dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
    context, outcome = context.to(dtype), outcome.to(dtype)
    zeros = torch.zeros_like(context[:, :1])
    left = torch.cat((zeros, context[:, :-1]), dim=1)
    right = torch.cat((outcome[:, 1:], zeros), dim=1)
    ordinary = ids != bos
    edge = torch.zeros_like(ordinary[:, :1])
    has_left = ordinary & torch.cat((edge, ordinary[:, :-1]), dim=1)
    valid = has_left & torch.cat((ordinary[:, 1:], edge), dim=1)
    keys = (ids == bos).long().cumsum(1)*vocab_size + ids
    stats = moments(left, right, valid)
    if last_only:
        keep = keys[:, :-1] == keys[:, -1:]
        total = (stats[:, :-1] * keep.unsqueeze(-1)).sum(1, keepdim=True)
        left, has_left = left[:, -1:], has_left[:, -1:]
    else:
        total = previous_totals(keys, stats)
    update = correction(total, left)
    return torch.where(has_left.unsqueeze(-1), update, 0.).to(projected.dtype)


class LexicalTransitionOperators(nn.Module):
    def __init__(self, width, vocab_size, bos):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos = bos
        self.project = Linear(width, 2*RANK, bias=False)
        self.write = Linear(RANK, width, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, h, ids, cache=None):
        features = self.project(norm(h))
        if cache is not None:
            start = cache.get_pos()
            end = start + ids.size(1)
            if cache.lexical_transitions is None:
                cache.lexical_transitions = (
                    ids.new_empty((ids.size(0), cache.max_seq_len)),
                    features.new_empty((features.size(0), cache.max_seq_len, features.size(-1))),
                )
            id_cache, feature_cache = cache.lexical_transitions
            id_cache[:, start:end] = ids
            feature_cache[:, start:end] = features
            ids, features = id_cache[:, :end], feature_cache[:, :end]
        response = transition_read(ids, features, self.vocab_size, self.bos,
                                   last_only=cache is not None and h.size(1) == 1)
        return h + self.write(response[:, -h.size(1):])
