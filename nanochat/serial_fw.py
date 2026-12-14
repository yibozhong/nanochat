"""LaCT-E2E memory inside or immediately after the final NanoChat block.

The attention prefix runs once. Each chunk reads four independent memories,
then runs the prediction head. Only the in-block variant also runs the
slow MLP per chunk. Both keep the full VJP in the outer autograd graph.
"""
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.depth_fw import _rms, _rms_vjp, _update, _wide
from nanochat.gpt import Linear


def load_adapter_base(model, path, data_manifest, source):
    """Load the stage-one model only. Never inherit its optimizer, RNG or data cursor."""
    parent = torch.load(path, weights_only=False, map_location='cpu', mmap=True)
    assert parent['run_id'] == source['adapter_base'] and parent['step'] == source['adapter_base_step']
    assert parent['data_manifest'] == data_manifest
    for key in ('architecture', 'variant', 'width', 'depth', 'heads', 'vocab_size', 'sequence_length'):
        assert parent['config'][key] == getattr(model.config, key), key
    assert not parent['config'].get('attention_window', 0)
    missing, extra = model.load_state_dict(parent['model'], strict=False)
    expected = {'fw.'+k for k in model.fw.state_dict()} if model.config.post_fw_adapter else set()
    assert not extra and set(missing) == expected, (missing, extra)


class SerialFW(nn.Module):
    heads = 4

    def __init__(self, config, *, projection_source=None):
        super().__init__()
        width = config.width
        d = self.dim = width // self.heads
        self.post = config.post_fw
        self.adapter = config.post_fw_adapter
        self.depth_parallel = config.fw_adapter_mode == 'depth'
        self.inner_optimizer = config.post_fw_inner_optimizer
        self.write_scale = config.post_fw_write_scale
        f = self.hidden = (4 if self.post else 8)*d
        rank = min(32 if self.post else 64, d)
        self.in_gain = nn.Parameter(torch.ones(width))
        self.out_gain = nn.Parameter(torch.ones(d))
        self.scale = nn.Parameter(torch.ones(width))
        self.shift = nn.Parameter(torch.zeros(width))
        if self.post:
            # Copy modules without sharing weights or consuming any RNG.
            # Identity Q/O preserves the initial function of the unprojected arm.
            self.q_proj = None if config.post_fw_no_qo else deepcopy(projection_source.c_q)
            self.o_proj = None if config.post_fw_no_qo else deepcopy(projection_source.c_proj)
            self.controls = nn.Linear(width, 5*self.heads)
            nn.init.normal_(self.controls.weight, std=.02)
            if config.post_fw_identity_qo:
                nn.init.eye_(self.q_proj.weight)
                nn.init.eye_(self.o_proj.weight)
            if config.post_fw_no_qo or config.post_fw_identity_qo:
                # When O is not zero, start at the vanilla function via existing
                # SiLU read gates. Their derivative at zero is 1/2.
                nn.init.zeros_(self.controls.weight[-self.heads:])
        else:
            self.q_proj = Linear(width, width, bias=False)
            self.o_proj = Linear(width, width, bias=False)
            self.controls = nn.Linear(width, 4*self.heads)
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
        # Create the only depth-specific parameter after all shared weights.
        if self.depth_parallel:
            self.depth_query = nn.Parameter(torch.randn(width) * .02)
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
        pre = ((_wide(x) if self.adapter else _rms(x)[0]) * self.in_gain).to(x.dtype)
        ctrl = F.linear(pre, self.controls.weight.to(x.dtype), self.controls.bias.to(x.dtype))
        rates = _wide(ctrl[..., :3*self.heads]).unflatten(-1, (self.heads, 3))
        rates = F.softplus(rates + self.base_lr_inv)
        beta = ctrl[..., 3*self.heads:4*self.heads].sigmoid()
        if self.post:
            beta = torch.stack((beta, F.silu(ctrl[..., 4*self.heads:])), dim=-1)
        query = pre if self.q_proj is None else self.q_proj(pre)
        q = F.silu(query * self.scale + self.shift)
        q = q.view(*x.shape[:-1], self.heads, self.dim)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-5)
        if not self.post:
            q = q * math.sqrt(self.dim / 192.)
        a, b = q.to(x.dtype).reshape(*x.shape[:-1], -1, self.rope_dim).chunk(2, -1)
        cos = self.cos[:, start:start+x.size(1)].to(x.dtype)
        sin = self.sin[:, start:start+x.size(1)].to(x.dtype)
        if self.depth_parallel:
            # The L layer states of a token share its original position.
            cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        return torch.cat((a*cos - b*sin, b*cos + a*sin), -1).view_as(q), rates, beta

    def read(self, q, last, weights, fc=None, proj=None, *, amplitude=None):
        if self.depth_parallel:
            batch, tokens, depth = q.shape[:3]
            q = q.flatten(1, 2)
        b, t, heads, d = q.shape
        rows = q.transpose(1, 2).reshape(b*heads, t, d)
        pair, down = weights.flatten(0, 1).split((2, 1), dim=1)
        gate, up = rows.bmm(pair.flatten(1, 2).mT).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        raw = hidden.bmm(down.squeeze(1))
        unit, inv = _rms(raw, 1e-5)
        if self.depth_parallel:
            values = (unit * self.out_gain).view(batch, heads, tokens, depth, d)
            values = values.permute(0, 2, 3, 1, 4).flatten(-2)
            keys, key_inv = _rms(values)
            attention = (keys * self.depth_query).sum(-1, keepdim=True).softmax(dim=2)
            mix = (attention * values).sum(2)
            # Preserve the last layer's read gates and use a single O per token.
            amp = amplitude[:, :, -1, :, None]
            correction = mix.to(last.dtype).view(batch, tokens, heads, d) * amp
            o = self.o_proj.weight.to(last.dtype)
            z = last + F.linear(correction.flatten(-2), o)
            return z, (rows, gate, up, hidden, unit, inv, o, amp, values, keys, key_inv, attention, mix)
        if self.post:
            amplitude = amplitude.transpose(1, 2).reshape(b*heads, t, 1)
            mem = (unit * self.out_gain).to(last.dtype) * amplitude
            mem = mem.view(b, heads, t, d).transpose(1, 2).reshape_as(last)
            proj = None if self.o_proj is None else self.o_proj.weight.to(last.dtype)
            # Vanilla's final RMSNorm has no affine parameters. Retain its
            # inverse RMS in the accumulation dtype for the exact inner VJP.
            z = last + (mem if proj is None else F.linear(mem, proj))
            # For adapters W(h + delta) is the sum of the two logits before
            # the shared softcap. An RMSNorm here would rescale the base logits.
            out, out_inv = (z, None) if self.adapter else _rms(z, torch.finfo(_wide(z).dtype).eps)
            trace = (rows, gate, up, hidden, unit, inv, proj, amplitude, out, out_inv)
            return out.to(last.dtype), trace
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
        if self.depth_parallel:
            q, gate, up, hidden, unit, inv, proj, amp, values, keys, key_inv, attention, mix = trace
            # Full VJP through both the weighted sum and its normalized keys.
            dm = (dh @ proj).unflatten(-1, (self.heads, self.dim)) * amp
            dm = _wide(dm.flatten(-2)).unsqueeze(2)
            ds = attention * ((values - mix.unsqueeze(2)) * dm).sum(-1, keepdim=True)
            dm = (attention * dm + _rms_vjp(ds * self.depth_query, keys, key_inv)).flatten(1, 2)
            rates, beta = rates.flatten(1, 2), beta.flatten(1, 2)
        elif self.post:
            q, gate, up, hidden, unit, inv, proj, amplitude, out, out_inv = trace
            dz = dh if self.adapter else _rms_vjp(_wide(dh), out, out_inv).to(q.dtype)
            dm = dz if proj is None else dz @ proj
        else:
            q, gate, up, hidden, unit, inv, pre, pre_inv, fc, proj, act, out, out_inv = trace
            dout = _rms_vjp(_wide(dh), out, out_inv).to(q.dtype)
            dpre = ((dout @ proj) * (2 * act)) @ fc
            dz = dout + _rms_vjp(_wide(dpre), pre, pre_inv).to(q.dtype)
            dm = dz @ self.o_proj.weight.to(q.dtype)
        dm = dm.unflatten(-1, (self.heads, self.dim)).transpose(1, 2).reshape_as(unit)
        if self.post and not self.depth_parallel:
            dm = dm * amplitude
        dy = _rms_vjp(_wide(dm) * self.out_gain, unit, inv).to(q.dtype)
        flat = tuple(x.flatten(0, 1) for x in state)
        rates = rates.transpose(1, 2).flatten(0, 1)
        decay = beta.mean(1).flatten()
        new = _update(flat, q, gate, up, hidden, dy, rates, decay, self.write_scale, self.inner_optimizer)
        return tuple(x.view_as(state[0]) for x in new)
