"""GPU checks for the two-state residual and its ordinary NTP gradients."""
import math
from dataclasses import asdict, replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.endpoint_flow import EndpointFlow, write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_schedule_and_endpoint_landing(gpu):
    flow = EndpointFlow(8).cuda()
    assert sum(p.numel() for p in flow.parameters()) == 31
    controls = flow().flatten(0, 1)
    assert torch.equal(controls[:, 0], torch.ones_like(controls[:, 0]))
    torch.testing.assert_close(controls[:, 1], 1 / torch.arange(16, 0, -1., device='cuda'))
    # With no more endpoint revisions, k=1 should trace a straight line.
    start, target = torch.randn(2, 3, 128, device='cuda').unbind()
    target = torch.nn.functional.normalize(target, dim=-1) * math.sqrt(128)
    h, p = start, target
    for i, control in enumerate(controls, 1):
        h, p = write(h, p, torch.zeros_like(h), control)
        torch.testing.assert_close(h, start + i/16 * (target-start), atol=4e-6, rtol=1e-5)
    assert torch.equal(h, p)


def test_nonuniform_write_and_gradients(gpu):
    flow = EndpointFlow(2).cuda()
    with torch.no_grad():
        flow.raw_k[1] = -.8
        flow.alpha[1] = .37
    h, p, u = [torch.randn(2, 3, 8, device='cuda', requires_grad=True) for _ in range(3)]
    got = torch.stack(write(h, p, u, flow()[0, 1]))
    proposal = p.double() + flow.alpha[1].double() * u.double()
    endpoint = proposal / (proposal.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps).sqrt()
    k = torch.log1p(flow.raw_k[1].double().exp())
    position = h.double() + (1 - (2/3)**k) * (endpoint-h.double())
    expected = torch.stack((position, endpoint))
    torch.testing.assert_close(got.double(), expected, atol=2e-6, rtol=1e-5)
    weights = torch.randn_like(got)
    params = (h, p, u, flow.alpha, flow.raw_k)
    measured = torch.autograd.grad((weights * got).sum(), params)
    reference = torch.autograd.grad((weights * expected).sum(), params)
    for grad, ref in zip(measured, reference):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-5)


def test_model_initialization_causality_cache_and_ntp(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, endpoint_flow=True), perturb=False)
    assert ConnectionConfig.from_checkpoint(asdict(model.config)) == model.config
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters())
    assert extra == model_cost(model.config)['additional_parameters'] == 4*cfg.depth-1
    opt, _ = optimizer_for(model)
    for param in model.endpoint.parameters():
        group, = [g for g in opt.param_groups if any(p is param for p in g['params'])]
        assert group['kind'] == 'adamw' and group['weight_decay'] == 0
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in vanilla.named_parameters():
            assert torch.equal(value, model.get_parameter(name))
        base = vanilla(ids)
        assert (model(ids) - base).norm() < .015 * base.norm()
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
    for param in model.endpoint.parameters():
        assert torch.isfinite(param.grad).all() and (param.grad != 0).all()
