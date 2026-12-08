"""Predict the response curve of FFN neurons from two causal n-gram tables."""
import torch
from torch import nn
from torch.nn import functional as F


def addresses(ids, vocab_size, rows):
    """Return row indices and validity masks for bigrams and trigrams ending here."""
    ids = ids.long()
    prev = F.pad(ids, (1, 0), value=-1)[:, :-1]
    prev2 = F.pad(ids, (2, 0), value=-1)[:, :-2]
    pair = prev.clamp_min(0)*vocab_size + ids
    triple = prev2.clamp_min(0)*vocab_size*vocab_size + pair

    def bucket(key, multiplier):
        mixed = (key ^ (key >> 23)) * multiplier
        return ((mixed ^ (mixed >> 32)) & 0x7fffffff).remainder(rows)
    return (bucket(pair, 0x2127599BF4325C37), prev >= 0,
            bucket(triple, 0x2545F4914F6CDD1D), prev2 >= 0)


class NgramMemory(nn.Module):
    def __init__(self, width, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.rows = 8*vocab_size
        dimension = width//4
        self.pair = nn.Embedding.from_pretrained(torch.zeros(self.rows, dimension), freeze=False)
        self.triple = nn.Embedding.from_pretrained(torch.zeros(self.rows, dimension), freeze=False)

    def forward(self, ids, cache=None):
        length = ids.size(1)
        if cache is not None:
            if cache.ngram_prefix is not None:
                ids = torch.cat([cache.ngram_prefix, ids], 1)
            cache.ngram_prefix = ids[:, -2:].detach().clone()
        p, pm, t, tm = addresses(ids, self.vocab_size, self.rows)
        p, pm, t, tm = (v[:, -length:] for v in (p,pm,t,tm))
        return torch.cat([self.pair(p)*pm.unsqueeze(-1), self.triple(t)*tm.unsqueeze(-1)], -1)


def centered_response(activation, shift):
    # Fused in the compiled block. Subtract in FP32 before storing the BF16 activation.
    a = activation.float()
    b = 1.5 * torch.tanh(shift.float() / 1.5)
    return (torch.relu(a+b).square() - torch.relu(b).square()).to(activation.dtype)
