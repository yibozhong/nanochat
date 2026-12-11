"""Multi-head attention over the FFN activations of one token."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.gpt import Linear, norm


class FFNDepthAttention(nn.Module):
    def __init__(self, inner_width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = inner_width // heads
        self.c_q = Linear(inner_width, inner_width, bias=False)
        self.c_k = Linear(inner_width, inner_width, bias=False)
        self.c_v = Linear(inner_width, inner_width, bias=False)
        self.c_proj = Linear(inner_width, inner_width, bias=False)
        bound = math.sqrt(3 / inner_width)
        for projection in (self.c_q, self.c_k, self.c_v, self.c_proj):
            nn.init.uniform_(projection.weight, -bound, bound)

    def forward(self, sources):
        bank = torch.stack(sources, dim=-2)  # (batch, token, layer, inner)
        head_shape = (self.heads, self.head_width)
        q = norm(self.c_q(sources[-1]).unflatten(-1, head_shape)) * 1.2
        k = norm(self.c_k(bank).unflatten(-1, head_shape)) * 1.2
        scores = (q.unsqueeze(-3).float() * k.float()).sum(-1) * (self.head_width ** -0.5)
        weights = scores.softmax(dim=-2)  # independent layer distribution for each head

        # V is linear and shared across layers. Mix each head's inputs first
        # so its slice of W_V is applied once per token, not once per layer.
        inputs = weights.transpose(-1, -2).to(bank.dtype) @ bank
        v_matrices = self.c_v.weight.to(bank.dtype).split(self.head_width, dim=0)
        values = [F.linear(inputs[..., h, :].contiguous(), matrix) for h, matrix in enumerate(v_matrices)]
        mixed = self.c_proj(torch.cat(values, dim=-1))
        return mixed, weights.mean(dim=-1)
