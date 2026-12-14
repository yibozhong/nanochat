"""Online SwiGLU with either a depth readout or a serial last-block readout.

Each batch row owns one fast state. Only the write from chunk i to i+1
is recurrent. The inner VJP is expressed as differentiable tensor operations
so ordinary backward also differentiates the online learning process.
"""
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from nanochat.connection_model import ConnectionModel
from nanochat.gpt import apply_rotary_emb


_NS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
       (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
       (2.8366, -3.0525, 1.2012))


def _wide(x):
    return x.float() if x.element_size() < 4 else x


def _rms(x, eps=1e-6):
    x = _wide(x)
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x * inv, inv


def _rms_vjp(dy, unit, inv):
    return inv * (dy - unit * (dy * unit).mean(-1, keepdim=True))


def _eager_ntp(logits, targets, observed):
    t = (_wide(logits) / 15.).tanh()
    capped = t * 15.
    ce = F.cross_entropy(capped.flatten(0, 1), targets.flatten(), reduction='none')
    grad = None
    if observed is not None:
        p = capped.softmax(-1)
        delta = p.scatter_add(-1, observed.long().unsqueeze(-1), -torch.ones_like(p[..., :1]))
        grad = (delta * (1. - t.square()) / observed.size(1)).to(logits.dtype)
    return ce.view_as(targets), grad


def _muon(momentum, dtype):
    # Pack all three matrices and all sequences together. In this orientation
    # the five polynomials only build D x D Gram matrices (D <= F).
    x = momentum.to(dtype).flatten(0, 1).mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in _NS:
        gram = x.bmm(x.mT)
        x = a*x + (b*gram + (c*gram).bmm(gram)).bmm(x)
    return x.mT.view_as(momentum)


def _match_rows(master, old, dim):
    return (master / (master.norm(dim=dim, keepdim=True) + 1e-5)
            * old.norm(dim=dim, keepdim=True)).to(old.dtype)


class DepthFW(nn.Module):
    def __init__(self, width, hidden, *, projection_source=None):
        super().__init__()
        rank = min(64, width)
        self.width = width
        self.hidden = hidden
        self.in_gain = nn.Parameter(torch.ones(width))
        self.scale = nn.Parameter(torch.ones(width))
        self.shift = nn.Parameter(torch.zeros(width))
        self.out_gain = nn.Parameter(torch.ones(width))
        self.query = nn.Parameter(torch.randn(width) * .02)
        self.controls = nn.Linear(width, 4)
        nn.init.normal_(self.controls.weight, std=.02)
        nn.init.zeros_(self.controls.bias)
        self.base_lr_inv = math.log(math.expm1(.001))
        # Low rank only at initialization. The recurrent matrices are dense.
        self.left = nn.ParameterList([nn.Parameter(torch.randn(hidden, rank) * (.5 / math.sqrt(rank)))
                                      for _ in range(2)])
        self.right = nn.ParameterList([nn.Parameter(torch.randn(rank, width) * (.5 / math.sqrt(width)))
                                       for _ in range(2)])
        self.down = nn.Parameter(torch.randn(width, hidden) / math.sqrt(hidden))
        self.register_buffer('eye', .5 * torch.eye(hidden, width), persistent=False)

        # Follow the 700M private Q/O initialization. Independent slow weights
        # share only the initial values of the final attention projections.
        self.q_proj = deepcopy(projection_source.c_q) if projection_source is not None else None
        self.o_proj = deepcopy(projection_source.c_proj) if projection_source is not None else None

    def initial(self, batch, dtype):
        # [B,3,F,D] in the order gate, up, down.T.
        inputs = [l @ r + self.eye for l, r in zip(self.left, self.right)]
        seed = torch.stack((*inputs, self.down.T))
        weights = seed.to(dtype).expand(batch, -1, -1, -1)
        return weights, seed.expand_as(weights), torch.zeros_like(seed).expand_as(weights)

    def encode(self, layers, cos, sin):
        # All tokens and depths in parallel. Every depth shares the token's RoPE position.
        pre = _rms(layers)[0] * self.in_gain
        ctrl = _wide(F.linear(pre.to(layers.dtype), self.controls.weight.to(layers.dtype),
                              self.controls.bias.to(layers.dtype)))
        rates = F.softplus(ctrl[..., :3] + self.base_lr_inv)
        beta = ctrl[..., 3].sigmoid()
        # Project all depths and tokens at once. Controllers still see pre.
        query = self.q_proj(pre.to(layers.dtype)) if self.q_proj is not None else pre
        q = F.silu(query * self.scale + self.shift)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-5) * math.sqrt(self.width / 192.)
        q = q.to(layers.dtype).reshape(*layers.shape[:2], -1, 2*cos.size(-1))
        q = apply_rotary_emb(q, cos, sin).view_as(layers)
        return q, rates, beta

    def read(self, q, last, weights):
        b, t, depth, d = q.shape
        rows = q.flatten(1, 2)
        pair, down = weights.split((2, 1), dim=1)
        gate, up = rows.bmm(pair.flatten(1, 2).mT).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        raw = hidden.bmm(down.squeeze(1)).view(b, t, depth, d)
        unit, inv = _rms(raw)
        values = unit * self.out_gain
        keys, key_inv = _rms(values)
        attn = (keys * self.query).sum(-1, keepdim=True).softmax(dim=2)
        mix = (attn * values).sum(2)
        # The depth scores use FW-space keys. A shared linear O on the
        # weighted values costs one projection per token after the reduction.
        delta = _wide(self.o_proj(mix.to(last.dtype))) if self.o_proj is not None else mix
        out, out_inv = _rms(last + delta, torch.finfo(mix.dtype).eps)
        trace = (rows, gate, up, hidden, unit, inv, values, keys, key_inv, attn, mix, out, out_inv)
        return out.to(last.dtype), trace

    def write(self, state, trace, dh, rates, beta):
        q, gate, up, hidden, unit, inv, values, keys, key_inv, attn, mix, out, out_inv = trace
        # Differentiate both the values and their contribution to the depth scores.
        dm = _rms_vjp(_wide(dh), out, out_inv)
        if self.o_proj is not None:
            # VJP of mix @ O.T. Keep O live for the outer meta-gradient.
            dm = _wide(dm.to(q.dtype) @ self.o_proj.weight.to(q.dtype))
        dm = dm.unsqueeze(2)
        ds = attn * ((values - mix.unsqueeze(2)) * dm).sum(-1, keepdim=True)
        dv = attn * dm + _rms_vjp(ds * self.query, keys, key_inv)
        dy = _rms_vjp(dv * self.out_gain, unit, inv).to(q.dtype).flatten(1, 2)
        return _update(state, q, gate, up, hidden, dy, rates.flatten(1, 2), beta.mean((1, 2)))


def _update(state, q, gate, up, hidden, dy, rates, decay, write_scale=1., inner_optimizer='muon'):
    # Independent state per sequence (depth FW) or sequence and head (serial FW).
    weights, master, momentum = state
    dz = dy.bmm(weights[:, 2].mT)
    sig = gate.sigmoid()
    dg = dz * up * sig * (1. + gate * (1. - sig))
    du = dz * F.silu(gate)
    # As in LaCT-E2E the controller emits gate, down, up learning rates.
    lg, ld, lu = rates.split(1, dim=-1)
    signed = -torch.stack((dg.mT.bmm((q * lg).to(q.dtype)),
                           du.mT.bmm((q * lu).to(q.dtype)),
                           (hidden * ld).to(q.dtype).mT.bmm(dy)), dim=1)
    momentum = signed + momentum * decay[:, None, None, None]
    # The buffer already includes the signed learning-rate-weighted gradient.
    # SGD uses it directly. Both paths keep the same row norms for reads.
    update = momentum if inner_optimizer == 'sgd' else _muon(momentum, q.dtype)
    master = master + (update if write_scale == 1. else _wide(update) * write_scale)
    read = torch.cat((_match_rows(master[:, :2], weights[:, :2], -1),
                      _match_rows(master[:, 2:], weights[:, 2:], -2)), dim=1)
    return read, master, momentum


class DepthFWModel(ConnectionModel):
    def __init__(self, config):
        super().__init__(config)
        if config.serial_fw or config.post_fw:
            from nanochat.serial_fw import SerialFW
            self.fw = SerialFW(config, projection_source=self.blocks[-1].attn if config.post_fw else None)
            if config.post_fw_adapter:
                self.requires_grad_(False)
                self.fw.requires_grad_(True)
        else:
            self.fw = DepthFW(config.width, config.depth_fw_hidden,
                              projection_source=self.blocks[-1].attn if config.depth_fw_qo else None)

    def prepare(self, device='cuda', dtype=torch.bfloat16, compile_blocks=False):
        super().prepare(device, dtype, compile_blocks)
        if compile_blocks:
            # Reuse a single compiled read/write across chunks, without unrolling
            # the time loop into a sequence-length-specific backward graph.
            for name in ('encode', 'read', 'write'):
                fn = getattr(self.fw, name)
                setattr(self.fw, name, torch.compile(fn, fullgraph=True, dynamic=False))
        return self

    def _chunk(self, state, last, q, rates, beta, head, targets, observed, dense, hidden_only):
        if self.config.post_fw:
            beta, amplitude = beta.unbind(-1)
            h, trace = self.fw.read(q, last, state[0], amplitude=amplitude)
        elif self.config.serial_fw:
            mlp = self.blocks[-1].mlp
            h, trace = self.fw.read(q, last, state[0], mlp.c_fc.weight, mlp.c_proj.weight)
        else:
            h, trace = self.fw.read(q, last, state[0])
        if observed is None and hidden_only:
            return h, state
        logits = F.linear(h, head)
        if targets is None:
            result = h if hidden_only else 15. * (_wide(logits) / 15.).tanh()
        if observed is not None or targets is not None:
            ntp = _eager_ntp
            if not dense and logits.is_cuda and logits.dtype != torch.float64 and logits.size(-1) <= 32768:
                from nanochat.depth_fw_ce import ntp
            loss, grad = ntp(logits, targets if targets is not None else observed, observed)
            if targets is not None:
                result = loss
            if observed is not None:
                state = self.fw.write(state, trace, grad @ head, rates, beta)
        return result, state

    def _scan(self, embeddings, idx, targets=None, dense=False, kv_cache=None, hidden_only=False, adapt=True,
              return_backbone=False):
        if not adapt and (self.training or kv_cache is not None):
            raise ValueError('Frozen FW is for stateless evaluation only')
        if kv_cache is not None and (targets is not None or torch.is_grad_enabled()):
            raise ValueError('Cached FW decoding requires inference without targets')
        start = kv_cache.get_pos() if kv_cache is not None else 0
        # Exactly one complete causal backbone pass, including the training case.
        from nanochat.gpt import norm
        depth_adapter = self.config.fw_adapter_mode == 'depth'
        if depth_adapter:
            _, layers = self.backbone(norm(embeddings), kv_cache, return_layers=True, token_ids=idx)
            layers = norm(layers)
        elif self.config.serial_fw or self.config.post_fw:
            last = self.backbone(norm(embeddings), kv_cache, token_ids=idx)
            # A frozen adapter adds a correction to the original LM head input.
            layers = (norm(last) if self.config.post_fw_adapter else last).unsqueeze(2)
        else:
            _, layers = self.backbone(norm(embeddings), kv_cache, return_layers=True, token_ids=idx)
        chunk = self.config.depth_fw_chunk
        skip = 0
        if start:
            state, pending, ids = kv_cache.depth_fw
            # Replay only the pending FW read when its final target becomes available.
            bank = torch.cat((pending, layers), dim=1)
            tokens = torch.cat((ids, idx), dim=1)
            if bank.size(1) > chunk:
                skip = pending.size(1)
                layers, idx, start = bank, tokens, start - skip
        else:
            state = self.fw.initial(idx.size(0), layers.dtype)
            bank, tokens = layers, idx
        length = idx.size(1)
        if self.config.post_fw or self.config.serial_fw:
            q, rates, beta = self.fw.encode(layers if depth_adapter else layers.squeeze(2), start)
        else:
            cos, sin = self.cos[:, start:start+length], self.sin[:, start:start+length]
            q, rates, beta = self.fw.encode(layers, cos, sin)
        head = self.lm_head.weight.to(layers.dtype)
        # Static training still differentiates all reads through the original
        # adapter parameters. No inner NTP gradient or state update is built.
        write = adapt and self.config.fw_adapter_mode != 'static'
        results = []
        for i in range(0, length, chunk):
            end = min(length, i+chunk)
            # Only visible NTP labels can drive adaptation. No write after the last chunk.
            observed = idx[:, i+1:end+1] if write and end < length else None
            labels = targets[:, i:end] if targets is not None else None
            args = (state, layers[:, i:end, -1], q[:, i:end], rates[:, i:end], beta[:, i:end],
                    head, labels, observed, dense, hidden_only)
            if self.config.activation_checkpoint and self.training and torch.is_grad_enabled():
                result, state = checkpoint(self._chunk, *args, use_reentrant=False)
            else:
                result, state = self._chunk(*args)
            results.append(result)
        if kv_cache is not None:
            tail = (bank.size(1)-1) // chunk * chunk
            kv_cache.depth_fw = state, bank[:, tail:].clone(), tokens[:, tail:].clone()
        output = torch.cat(results, dim=1)[:, skip:]
        return (output, layers.squeeze(2)) if return_backbone else output

    def hidden_from_embeddings(self, embeddings, idx, kv_cache=None):
        return self._scan(embeddings, idx, kv_cache=kv_cache, hidden_only=True)

    def forward(self, idx, targets=None, dense=False, kv_cache=None, loss_reduction='mean', *, input_embeddings=None, adapt=True):
        if targets is not None and (targets.shape != idx.shape or loss_reduction not in ('none', 'sum', 'mean')):
            raise ValueError('Expected pre-shifted [batch, time] targets and none/sum/mean reduction')
        embeddings = self.wte(idx) if input_embeddings is None else input_embeddings
        aux = self.config.post_fw_aux_weight if self.training and targets is not None else 0.
        result = self._scan(embeddings, idx, targets, dense, kv_cache, adapt=adapt, return_backbone=bool(aux))
        if aux:
            result, backbone = result
        if targets is not None and loss_reduction != 'none':
            result = result.sum()
            if loss_reduction == 'mean':
                result = result / (targets != -100).sum()
        if not aux:
            return result
        # Only the outer training objective changes. All FW writes still use
        # the exact online NTP gradient. The second read reuses the one trunk pass.
        from nanochat.gpt import norm
        base = self.readout(norm(backbone), targets, dense=dense, loss_reduction=loss_reduction)
        if loss_reduction == 'mean':
            self.training_ce = (result.detach(), base.detach())
        return self.config.post_fw_online_weight * result + aux * base
