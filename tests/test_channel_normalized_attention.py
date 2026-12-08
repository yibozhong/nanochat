"""Fused attention and all four VJPs against two independent FlashAttention calls."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.channel_normalized_attention import channel_attention
from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for
from nanochat.engine import KVCache


def reference(q, k, v, g, u=None):
    def flash(value):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                value.transpose(1, 2),
                is_causal=True,
                enable_gqa=q.size(2) != k.size(2),
            ).transpose(1, 2)

    numerator = flash((g.float() * v.float()).to(v.dtype))
    denominator = flash(g.to(v.dtype))
    if u is not None:
        base = flash(v).float()
        return ((base + u * (numerator.float() - base)) / (1 + u * (denominator.float() - 1))).to(v.dtype)
    return (numerator.float() / denominator.float()).to(v.dtype)


def relative(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-8)).item()


@pytest.mark.parametrize(
    'length,heads,kv_heads,dim,dtype',
    [(19, 2, 2, 32, torch.float16), (135, 4, 2, 64, torch.bfloat16), (2048, 4, 4, 128, torch.bfloat16)],
)
@pytest.mark.parametrize('select', [False, True])
def test_flash_reference(length, heads, kv_heads, dim, dtype, select):
    torch.manual_seed(42)

    def sample(h):
        return torch.randn(1, length, h, dim, device='cuda', dtype=dtype, requires_grad=True)

    q, k, v, logits = sample(heads), sample(kv_heads), sample(kv_heads), sample(kv_heads)
    inputs = (q, k, v, logits)
    g = (2 * logits.float().sigmoid()).to(dtype)
    u = None
    if select:
        query_logits = sample(heads)
        u = query_logits.float().tanh()
        inputs += (query_logits,)
    out = channel_attention(q, k, v, g, query_gate=u)
    ref = reference(q, k, v, g, u)
    dy = torch.randn_like(out)
    actual = torch.autograd.grad(out, inputs, dy, retain_graph=True)
    wanted = torch.autograd.grad(ref, inputs, dy)
    errors = [relative(a, b) for a, b in zip((out, *actual), (ref, *wanted))]
    print('CHANNEL_REFERENCE', length, dim, errors, flush=True)
    tol = 0.025 if dtype == torch.bfloat16 else 0.005
    assert all(torch.isfinite(x).all() for x in (out, *actual)) and max(errors) < tol, errors
    with torch.no_grad():
        ones = torch.ones_like(g)
        vanilla = reference(q, k, v, ones)
        assert relative(channel_attention(q, k, v, ones, query_gate=u), vanilla) < tol
        if select:
            assert relative(channel_attention(q, k, v, g, query_gate=torch.zeros_like(u)), vanilla) < tol
            assert relative(channel_attention(q, k, v, g, query_gate=torch.ones_like(u)), reference(q, k, v, g)) < tol


@pytest.mark.parametrize('select', [False, True])
def test_window_and_cache_offset(select):
    torch.manual_seed(319)
    q = torch.randn(2, 5, 4, 32, device='cuda', dtype=torch.float16, requires_grad=True)
    k, v, g = (torch.randn(2, 13, 2, 32, device='cuda', dtype=q.dtype, requires_grad=True) for _ in range(3))
    g = 2 * g.sigmoid()
    # The tiny oracle forms only Tq x Tk scores, with bottom-right causal alignment.
    qs = q.float().transpose(1, 2)
    ks, vs, gs = (x.float().repeat_interleave(2, 2).transpose(1, 2) for x in (k, v, g))
    dist = torch.arange(5, device='cuda')[:, None] + 8 - torch.arange(13, device='cuda')
    a = ((qs @ ks.transpose(-1, -2)) * 32**-0.5).masked_fill((dist < 0) | (dist > 2), -torch.inf).softmax(-1)
    u = torch.randn_like(q, dtype=torch.float32).tanh().requires_grad_() if select else None
    num, den = a @ (vs * gs), a @ gs
    if select:
        weight = u.transpose(1, 2)
        base = a @ vs
        num, den = base + weight * (num - base), 1 + weight * (den - 1)
    ref = (num / den).transpose(1, 2)
    out = channel_attention(q, k, v, g, 2, query_gate=u)
    dy = torch.randn_like(out)
    inputs = (q, k, v, g, u) if select else (q, k, v, g)
    exact = torch.autograd.grad(ref, inputs, dy.float(), retain_graph=True)
    grads = torch.autograd.grad(out, inputs, dy)
    assert max(relative(x, y) for x, y in zip((out, *grads), (ref, *exact))) < 0.006


@pytest.mark.parametrize('kernel', ['channel_normalized', 'query_channel'])
def test_integrated_ntp_and_cached_decode(kernel):
    configure_attention('fa2')
    cfg = ConnectionConfig(
        width=64, heads=1, depth=2, vocab_size=128, sequence_length=64, residual_projection_init='normal'
    )
    torch.manual_seed(42)
    vanilla = ConnectionModel(cfg).prepare()
    torch.manual_seed(42)
    model = ConnectionModel(replace(cfg, attention_kernel=kernel)).prepare()
    weights = dict(model.named_parameters())
    for name, param in vanilla.named_parameters():
        assert torch.equal(param, weights[name]), name
    gates = [b.attn.channel_gate.weight for b in model.blocks]
    opt, _ = optimizer_for(model)
    muon = {id(p) for g in opt.param_groups if g['kind'] == 'muon' for p in g['params']}
    assert all(id(p) in muon and p.count_nonzero() == 0 for p in gates)
    ids = torch.randint(0, 128, (1, 37), device='cuda')
    with torch.no_grad():
        assert relative(model(ids), vanilla(ids)) < 0.007
    model(ids, ids.roll(-1, 1)).backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in gates)
    with torch.no_grad():
        for p in gates:
            p.normal_(std=0.12)
    if kernel == 'query_channel':
        opt.zero_grad(set_to_none=True)
        for block in model.blocks:
            assert block.attn.query_gate.weight.count_nonzero() == 0
            assert torch.all(block.attn.query_gate_bias == 2)
            assert id(block.attn.query_gate.weight) in muon and id(block.attn.query_gate_bias) not in muon
        model(ids, ids.roll(-1, 1)).backward()
        for block in model.blocks:
            for p in (block.attn.query_gate.weight, block.attn.query_gate_bias):
                assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
            with torch.no_grad():
                block.attn.query_gate.weight.normal_(std=.25)
    with torch.no_grad():
        expected = model(ids)
        altered = ids.clone()
        altered[:, 23:] = (altered[:, 23:] + 9) % 128
        assert torch.equal(expected[:, :23], model(altered)[:, :23])
        first = KVCache(1, 1, 64, 64, 2, 'cuda', torch.bfloat16)
        multiple = KVCache(2, 1, 64, 64, 2, 'cuda', torch.bfloat16)
        model(ids[:, :14], kv_cache=first)
        multiple.prefill(first)
        actual = model(ids[:, 14:].expand(2, -1).contiguous(), kv_cache=multiple)
        assert multiple.get_pos() == 37 and relative(actual, expected[:, 14:].expand_as(actual)) < 0.01
