from dataclasses import replace
import math

import pytest
import torch

from nanochat.chord_expiry import message_read, split_write
from nanochat.chord_token_controls import reference_write
from nanochat.chord_triton import TokenWrite
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_lifetimes_and_full_force_normalization(gpu):
    def sample(*shape):
        return torch.randn(*shape, device='cuda', requires_grad=True)
    count, width, groups = 7, 16, 2
    forces = sample(count, 3, width)
    routes = sample(count, groups, 2, width // groups + 1)
    gains = sample(count, 2, width)
    queries = sample(count, 3, width)
    queue = (torch.zeros_like(queries[0]),) * 4
    messages, actual, expected = [], [], []
    for i in range(count):
        actual.append(message_read(queries[i], queue, gains[i]))
        x = queries[i].double()
        for end, m in messages:
            if end >= i:
                x = x + (1 + 2 * gains[i, int(end > i)].double().tanh()) * m
        expected.append(x * (x.square().mean(-1, True) + torch.finfo(torch.float32).eps).rsqrt())
        permanent, near, last = split_write(forces[i], routes[i], queue[1], .05)
        queue = near, queue[2], queue[3], last
        u = forces[i].double().reshape(3, groups, -1)
        route = routes[i].double()
        scaled = u / (.25 + u.square().mean(-1, True)).sqrt() / math.sqrt(width // groups)
        logits = torch.einsum('bgd,gkd->bgk', scaled, route[..., :-1]) + route[..., -1]
        short, conditional = logits.sigmoid().unbind(-1)
        medium = (1 - short) * conditional
        messages.extend([(i + 1, (short[..., None] * u).flatten(1)),
                         (i + 4, (medium[..., None] * u).flatten(1))])
        full_rms = (forces[i].double().square().mean(-1, True) + .05**2).sqrt()
        actual.append(permanent)
        expected.append(((1 - short - medium)[..., None] * u).flatten(1) / full_rms)
    out, ref = torch.stack(actual), torch.stack(expected)
    torch.testing.assert_close(out.double(), ref, atol=5e-6, rtol=2e-5)
    variables = forces, routes, gains, queries
    probe = torch.randn_like(out)
    for a, b in zip(torch.autograd.grad(out, variables, probe), torch.autograd.grad(ref, variables, probe.double())):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize('terminal', [False, True])
def test_prenormalized_chord_triton_vjp(gpu, terminal):
    h, v = (torch.randn(3, 8, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    force = torch.randn_like(h, dtype=torch.float32, requires_grad=True)
    controls = torch.rand(3, 8, 6, device='cuda', requires_grad=True)
    args = h, v, force, controls, 1e-6, terminal, .05, False, False, True
    out = tuple(x for x in TokenWrite.apply(*args) if x is not None)
    ref = tuple(x for x in reference_write(*args) if x is not None)
    probes = tuple(torch.randn_like(x) for x in out)
    grads = torch.autograd.grad(out, args[:4], probes)
    expected = torch.autograd.grad(ref, args[:4], probes)
    for a, b in zip((*out, *grads), (*ref, *expected)):
        assert (a.float()-b.float()).norm() <= .012*b.float().norm() + 2e-5


def test_chord_expiry_init_gradients_cache_and_optimizer(gpu):
    cfg = ConnectionConfig(depth=3, width=128, heads=1, sequence_length=32, vocab_size=256, streams=1,
                           residual_dynamics='ngpt_lookahead', velocity_init='token', chord_soft_force_tau=.05,
                           chord_six_controls='learned_dynamic', chord_update_based=True,
                           ngpt_velocity_mode='lookahead_split_learned_beta', residual_projection_init='zero',
                           chord_velocity_geometry='project_only', fuse_chord_read_norm=True, ngpt_force_rms_floor=1e-6)
    parent = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, chord_expiry=True), perturb=False)
    ids, targets = inputs()
    with torch.no_grad():
        assert all(torch.equal(p, model.get_parameter(name)) for name, p in parent.named_parameters())
        assert torch.equal(parent(ids), model(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % cfg.vocab_size
        assert torch.equal(full[:, :8], model(changed)[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        parts = [model(ids[:, a:b].contiguous(), kv_cache=cache) for a, b in ((0, 4), (4, 7), (7, 16))]
        assert cache.get_pos() == 16 and (torch.cat(parts, 1)-full).norm() < .025*full.norm()
    # Equal initial steps and zero lookahead make the loss independent of v0.
    velocity = model.velocity_embedding.weight
    neutral_grad, = torch.autograd.grad(model(ids, targets), velocity)
    assert torch.count_nonzero(neutral_grad) == 0
    with torch.no_grad():
        for block in model.blocks:
            for site in (block.attn_residual, block.mlp_residual):
                site.mu.fill_(.4)
    loss = model(ids, targets)
    loss.backward()
    assert torch.isfinite(loss)
    opt, _ = optimizer_for(model)
    for p in (model.expiry_controls, model.horizon_gains, model.velocity_embedding.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        assert sum(x is p for g in opt.param_groups for x in g['params']) == 1
