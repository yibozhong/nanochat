"""MeanFlow residual arithmetic, token gates and packed NTP integration."""
from dataclasses import asdict, replace

import pytest
import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.mean_flow import MeanFlow, write
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


@torch.no_grad()
def test_schedule_conservation_and_terminal_write(gpu):
    flow = MeanFlow(8, 512).cuda()
    assert sum(p.numel() for p in flow.parameters()) == 7695
    assert len(flow()) == 16 and flow()[-1] is None
    assert not flow.weight.count_nonzero() and not flow.bias.count_nonzero()
    # For R=4 and a half-open gate, a single write of 8 is seen as 5, 1, 1, 1.
    h = torch.zeros(2, 3, 512, device='cuda')
    u = torch.zeros_like(h)
    for i, control in enumerate(flow()[-4:]):
        f = torch.full_like(h, 8. if i == 0 else 0.)
        h, u = write(h, u, torch.randn_like(h), f, control)
        torch.testing.assert_close(h, torch.full_like(h, 5. + i))
    assert u is None

    flow.weight.normal_(std=.03)
    flow.bias.normal_()
    h = torch.randn_like(h)
    u = torch.zeros_like(h)
    total = h.double()
    for remaining, control in zip(range(16, 0, -1), flow(), strict=True):
        q = torch.nn.functional.rms_norm(h, (512,))
        f = torch.randn_like(h)
        total = total + f.double()
        h, u = write(h, u, q, f, control)
        implied = h if remaining == 1 else h + (remaining-1)*u
        torch.testing.assert_close(implied.double(), total, atol=1e-5, rtol=1e-5)
    assert u is None


def test_token_gate_and_gradients(gpu):
    flow = MeanFlow(2, 8).cuda()
    with torch.no_grad():
        flow.weight[1].normal_(std=.25)
        flow.bias[1] = -.3
    h, u, q, f = [torch.randn(2, 3, 8, device='cuda', requires_grad=True) for _ in range(4)]
    actual = torch.stack(write(h, u, q, f, flow()[1]))
    g = torch.nn.functional.linear(q.double(), flow.weight[1:2].double(), flow.bias[1:2].double()).sigmoid()
    assert g.std() > 0
    # Oracle uses the remaining displacement, independently of the velocity update.
    position = h.double() + u.double() + (1 + 2*g) * f.double()/3
    velocity = (h.double() + 3*u.double() + f.double() - position)/2
    expected = torch.stack((position, velocity))
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=1e-5)
    probe = torch.randn_like(actual)
    params = (h, u, q, f, flow.weight, flow.bias)
    measured = torch.autograd.grad((probe * actual).sum(), params)
    reference = torch.autograd.grad((probe * expected).sum(), params)
    for grad, ref in zip(measured, reference):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-5)


def test_incompatible_configs_and_archived_checkpoint(gpu):
    for flag in ('frame_transport', 'writer_expiry', 'source_channel', 'vanilla_value_embeddings'):
        with pytest.raises(ValueError, match='MeanFlow'):
            ConnectionConfig(mean_flow=True, **{flag: True})
    assert not ConnectionConfig.from_checkpoint({'endpoint_flow': False}).mean_flow
    with pytest.raises(ValueError, match='archived'):
        ConnectionConfig.from_checkpoint({'endpoint_flow': True})


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, mean_flow=True), perturb=False)
    assert ConnectionConfig.from_checkpoint(asdict(model.config)) == model.config
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters())
    assert extra == model_cost(model.config)['additional_parameters'] == (2*cfg.depth-1)*(cfg.width+1)
    opt, _ = optimizer_for(model)
    for param in model.mean_flow.parameters():
        group, = [g for g in opt.param_groups if any(p is param for p in g['params'])]
        assert group['kind'] == 'adamw' and group['weight_decay'] == 0
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in vanilla.named_parameters():
            assert torch.equal(value, model.get_parameter(name))
        base = vanilla(ids)
        assert torch.equal(model(ids), base)
        model.mean_flow.weight.normal_(std=.01)
        model.mean_flow.bias.normal_(std=.05)
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 11) % cfg.vocab_size
        assert torch.equal(model(changed)[:, :8], full[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([model(ids[:, lo:hi].contiguous(), kv_cache=cache)
                             for lo, hi in ((0, 7), (7, 8), (8, 16))], dim=1)
        assert cache.get_pos() == ids.size(1) and (decoded-full).norm() < .025 * full.norm()
    loss = model(ids, labels)
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.mean_flow.parameters():
        assert torch.isfinite(param.grad).all()
        assert (param.grad.reshape(2*cfg.depth-1, -1).norm(dim=1) > 0).all()
