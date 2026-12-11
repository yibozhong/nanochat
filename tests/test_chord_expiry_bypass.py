from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nanochat.chord_expiry import bypass_parts, bypass_read, effective_gains, expiry_block
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from test_momentum import gpu, inputs, make


def test_impulse_is_read_once_and_four_times(gpu):
    width = 128
    h = torch.full((2, 8, width), .25, device='cuda')
    v = torch.zeros_like(h)
    queue = (v,) * 5
    read_args = []
    received = []
    force = torch.ones_like(h)

    def branch(q, *args):
        read_args.append(q.clone())
        return force if len(read_args) == 1 else v

    def write(h, v, full_force, control):
        received.append(full_force)
        return h, v

    route = torch.zeros(2, 2, 2, width//2 + 1, device='cuda')
    gains = torch.stack([torch.full_like(h[0, 0], .2), torch.full_like(h[0, 0], -.35)])
    for i in range(4):
        site = SimpleNamespace(read=lambda h, v: (h, None), write=write, terminal=False)
        last = SimpleNamespace(read=site.read, write=write, terminal=i == 3)
        block = SimpleNamespace(attn_residual=site, mlp_residual=last, compiled_attention=branch, compiled_mlp=branch)
        _, _, queue = expiry_block(block, h, v, queue, None, None, route=route, gains=(gains, gains),
                                   read=bypass_read, split=bypass_parts, bypass=True)
    one, four = effective_gains(gains).unbind(0)
    for i, q in enumerate(read_args):
        expected = h + (one * .5 if i == 1 else 0) + (four * .25 if 1 <= i <= 4 else 0)
        torch.testing.assert_close(q, expected)
        assert torch.equal(received[i], force if i == 0 else v)


def trace_writes(model, ids):
    states = []
    with ExitStack() as stack:
        for block in model.blocks:
            for site in (block.attn_residual, block.mlp_residual):
                def record(h, v, force, controls, *, original=site.write, **kwargs):
                    nh, nv = original(h, v, force, controls, **kwargs)
                    states.append((force, nh, nv))
                    return nh, nv
                stack.enter_context(patch.object(site, 'write', record))
        logits = model(ids)
    return states, logits


@pytest.mark.parametrize('compile_blocks', [False, True])
def test_active_chord_equivalence_and_learnable_reads(gpu, compile_blocks):
    c = ConnectionConfig(depth=3, width=128, heads=1, sequence_length=32, vocab_size=256, streams=1,
                         residual_dynamics='ngpt_lookahead', velocity_init='token', chord_soft_force_tau=.05,
                         chord_six_controls='learned_dynamic', chord_update_based=True,
                         ngpt_velocity_mode='lookahead_split_learned_beta', residual_projection_init='zero',
                         chord_velocity_geometry='project_only', ngpt_force_rms_floor=1e-6, fuse_chord_read_norm=True)
    parent = make(c, compiled=compile_blocks, perturb=True)
    candidate = make(replace(c, chord_expiry=True, chord_expiry_bypass=True), compiled=compile_blocks, perturb=False)
    ids, targets = inputs()
    with torch.no_grad():
        for b in parent.blocks:
            for site in (b.attn_residual, b.mlp_residual):
                site.mu.fill_(.4)
                site.raw_parallel.add_(.2)
                site.token_weight.normal_(std=.02)
        keys = candidate.load_state_dict(parent.state_dict(), strict=False)
        assert set(keys.missing_keys) == {'expiry_controls', 'horizon_gains'} and not keys.unexpected_keys
        assert not torch.count_nonzero(effective_gains(candidate.horizon_gains))
        baseline, logits = trace_writes(parent, ids)
        actual, out = trace_writes(candidate, ids)
        assert len(baseline) == len(actual) == 2*c.depth
        for i, (ref, got) in enumerate(zip(baseline, actual)):
            assert ref[0].count_nonzero() and (ref[2] is None) == (i == len(actual)-1)
            for a, b in zip(ref, got):
                if a is None:
                    assert b is None
                else:
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(logits, out, rtol=0, atol=0)
    opt, _ = optimizer_for(candidate)
    assert all(sum(x is p for g in opt.param_groups for x in g['params']) == 1
               for p in (candidate.horizon_gains, candidate.expiry_controls))
    candidate(ids, targets).backward()
    grad = candidate.horizon_gains.grad
    assert torch.isfinite(grad).all() and (grad.float().norm(dim=-1) > 0).all()
    with torch.no_grad():
        candidate.horizon_gains[:, 0].fill_(.2)
        candidate.horizon_gains[:, 1].fill_(-.35)
        active = candidate(ids)
        assert not torch.equal(active, logits)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % c.vocab_size
        assert torch.equal(candidate(changed)[:, :8], active[:, :8])
        cache = KVCache(2, c.heads, 32, c.width//c.heads, c.depth, 'cuda', torch.bfloat16)
        pieces = [candidate(ids[:, a:b].contiguous(), kv_cache=cache) for a,b in ((0,8),(8,16))]
        assert cache.get_pos() == 16 and (torch.cat(pieces, 1)-active).norm() < .025*active.norm()
    candidate.zero_grad(set_to_none=True)
    candidate(ids, targets).backward()
    route_grad = candidate.expiry_controls.grad
    assert torch.isfinite(route_grad).all() and route_grad.norm() > 0
