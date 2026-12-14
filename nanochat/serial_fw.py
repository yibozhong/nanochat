"""LaCT-E2E final-block memory for a vanilla NanoChat backbone.

The attention prefix runs once. Each chunk reads four independent memories,
then runs the original final MLP and prediction head. All terms of the
inner VJP remain in the outer autograd graph, including the slow MLP.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.depth_fw import _rms, _rms_vjp, _update, _wide
from nanochat.gpt import Linear


class SerialFW(nn.Module):
    heads = 4

    def __init__(self, config):
        super().__init__()
        width = config.width
        d = self.dim = width // self.heads
        f = self.hidden = 8*d
        rank = min(64, d)
        self.in_gain = nn.Parameter(torch.ones(width))
        self.out_gain = nn.Parameter(torch.ones(d))
        self.scale = nn.Parameter(torch.ones(width))
        self.shift = nn.Parameter(torch.zeros(width))
        self.q_proj = Linear(width, width, bias=False)
        self.o_proj = Linear(width, width, bias=False)
        self.controls = nn.Linear(width, 4*self.heads)
        # The 700M private projections copy nonzero N(0,.02) attention weights.
        # Draw directly here to leave NanoChat's zero attention O unchanged.
        for proj in (self.q_proj, self.o_proj, self.controls):
            nn.init.normal_(proj.weight, std=.02)
        nn.init.zeros_(self.controls.bias)
        self.base_lr_inv = math.log(math.expm1(.001))
        # Keep each head as a separate matrix for the outer Muon optimizer.
        self.left = nn.ParameterList(nn.Parameter(torch.randn(f, rank) * (.5 / math.sqrt(rank)))
                                     for _ in range(2*self.heads))
        self.right = nn.ParameterList(nn.Parameter(torch.randn(rank, d) * (.5 / math.sqrt(d)))
                                      for _ in range(2*self.heads))
        self.down = nn.ParameterList(nn.Parameter(torch.randn(d, f) / math.sqrt(f))
                                     for _ in range(self.heads))
        self.register_buffer('eye', .5 * torch.eye(f, d), persistent=False)
        # Use the reference's 64-channel RoPE groups, base and rotation sign.
        self.rope_dim = math.gcd(width, 64)
        freq = 1. / (1_000_000 ** (torch.arange(0, self.rope_dim, 2).float() / self.rope_dim))
        phase = torch.outer(torch.arange(config.sequence_length).float(), freq)
        self.register_buffer('cos', phase.cos()[None, :, None], persistent=False)
        self.register_buffer('sin', phase.sin()[None, :, None], persistent=False)

    def initial(self, batch, dtype):
        # Keep batch first for KV-cache expansion. Flatten batch and head only for BMM.
        pair = torch.stack(list(self.left)).bmm(torch.stack(list(self.right))) + self.eye
        pair = pair.view(self.heads, 2, self.hidden, self.dim)
        seed = torch.cat((pair, torch.stack(list(self.down)).mT.unsqueeze(1)), 1)
        master = seed.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        return seed.to(dtype).expand_as(master), master, torch.zeros_like(seed).expand_as(master)

    def encode(self, x, start):
        pre = (_rms(x)[0] * self.in_gain).to(x.dtype)
        ctrl = F.linear(pre, self.controls.weight.to(x.dtype), self.controls.bias.to(x.dtype))
        rates = _wide(ctrl[..., :3*self.heads]).unflatten(-1, (self.heads, 3))
        rates = F.softplus(rates + self.base_lr_inv)
        beta = ctrl[..., 3*self.heads:].sigmoid()
        q = F.silu(self.q_proj(pre) * self.scale + self.shift)
        q = q.view(*x.shape[:2], self.heads, self.dim)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-5) * math.sqrt(self.dim / 192.)
        a, b = q.to(x.dtype).reshape(*x.shape[:2], -1, self.rope_dim).chunk(2, -1)
        cos = self.cos[:, start:start+x.size(1)].to(x.dtype)
        sin = self.sin[:, start:start+x.size(1)].to(x.dtype)
        return torch.cat((a*cos - b*sin, b*cos + a*sin), -1).view_as(q), rates, beta

    def read(self, q, last, weights, fc, proj):
        b, t, heads, d = q.shape
        rows = q.transpose(1, 2).reshape(b*heads, t, d)
        pair, down = weights.flatten(0, 1).split((2, 1), dim=1)
        gate, up = rows.bmm(pair.flatten(1, 2).mT).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        raw = hidden.bmm(down.squeeze(1))
        unit, inv = _rms(raw, 1e-5)
        mem = (unit * self.out_gain).view(b, heads, t, d).transpose(1, 2).reshape_as(last)
        z = last + self.o_proj(mem.to(last.dtype))
        # Same ReLU^2 MLP and RMSNorm epsilon as the ordinary final NanoChat block.
        eps = torch.finfo(_wide(z).dtype).eps
        pre, pre_inv = _rms(z, eps)
        fc, proj = fc.to(z.dtype), proj.to(z.dtype)
        act = F.relu(F.linear(pre.to(z.dtype), fc))
        out, out_inv = _rms(z + F.linear(act.square(), proj), eps)
        trace = (rows, gate, up, hidden, unit, inv, pre, pre_inv, fc, proj, act, out, out_inv)
        return out.to(z.dtype), trace

    def write(self, state, trace, dh, rates, beta):
        q, gate, up, hidden, unit, inv, pre, pre_inv, fc, proj, act, out, out_inv = trace
        dout = _rms_vjp(_wide(dh), out, out_inv).to(q.dtype)
        dpre = ((dout @ proj) * (2 * act)) @ fc
        dz = dout + _rms_vjp(_wide(dpre), pre, pre_inv).to(q.dtype)
        dm = dz @ self.o_proj.weight.to(q.dtype)
        dm = dm.unflatten(-1, (self.heads, self.dim)).transpose(1, 2).reshape_as(unit)
        dy = _rms_vjp(_wide(dm) * self.out_gain, unit, inv).to(q.dtype)
        flat = tuple(x.flatten(0, 1) for x in state)
        rates = rates.transpose(1, 2).flatten(0, 1)
        decay = beta.mean(1).flatten()
        new = _update(flat, q, gate, up, hidden, dy, rates, decay)
        return tuple(x.view_as(state[0]) for x in new)
