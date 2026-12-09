from dataclasses import replace

import pytest
import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.frame_transport import initial_frame, write
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


@pytest.mark.parametrize('zero', [False, True])
def test_closed_form_against_dense_orthogonal_solve(gpu, zero):
    torch.manual_seed(17)
    axes = torch.randn(2, 5, 8, device='cuda', requires_grad=True)
    proposal = torch.randn_like(axes[0]) if not zero else torch.zeros_like(axes[0])
    proposal.requires_grad_()
    control = torch.randn(3, device='cuda', requires_grad=True)
    measured = torch.stack(write(axes.unbind(), proposal, control))
    a, b = axes.double().unbind()
    u = proposal.double()
    phi = control[1].double()
    p = phi.cos()*a + phi.sin()*b
    z = control[2].double().sigmoid()*u / (.05**2 + u.square().mean(-1, keepdim=True)).sqrt()
    product = z.unsqueeze(-1)*p.unsqueeze(-2)/a.size(-1)
    A = product - product.transpose(-1, -2)
    eye = torch.eye(a.size(-1), device='cuda', dtype=torch.float64)
    X = axes.double().permute(1,2,0)
    ref = torch.linalg.solve(eye-A, (eye+A)@X).permute(2,0,1)
    torch.testing.assert_close(measured.double(), ref, atol=2e-6, rtol=1e-5)
    weights = torch.randn_like(measured)
    variables = axes, proposal, control
    estimated = torch.autograd.grad((measured*weights).sum(), variables)
    oracle = torch.autograd.grad((ref*weights).sum(), variables)
    for got, expected in zip(estimated, oracle):
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-5)
    gram = lambda value: torch.einsum('itd,jtd->ijt', value, value)
    torch.testing.assert_close(gram(measured), gram(axes), rtol=3e-5, atol=2e-5)
    if zero:
        assert torch.equal(axes, measured)


def test_model_initialization_causality_cache_routing_and_readout(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, frame_transport=True), perturb=False)
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in vanilla.named_parameters():
            assert torch.equal(value, model.get_parameter(name))
        assert torch.equal(model(ids), vanilla(ids))
        embedding = model.wte(ids)
        h, t = initial_frame(embedding)
        torch.testing.assert_close((h.float()*t.float()).sum(-1), torch.zeros_like(h[...,0]).float(), atol=1e-6, rtol=0)
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+11)%cfg.vocab_size
        assert torch.equal(model(changed)[:,:8], full[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded = torch.cat([model(ids[:,lo:hi].contiguous(),kv_cache=cache)
                             for lo,hi in ((0,7),(7,8),(8,16))], dim=1)
        assert cache.get_pos()==ids.size(1) and (decoded-full).norm()<.025*full.norm()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    assert model_cost(model.config)['additional_parameters']==6*cfg.depth==model.frame_controls.numel()
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters())==6*cfg.depth
    opt, _ = optimizer_for(model)
    routing, = [g for g in opt.param_groups if any(p is model.frame_controls for p in g['params'])]
    assert routing['kind']=='adamw' and routing['weight_decay']==0
    model(ids,labels).backward()
    grad = model.frame_controls.grad
    assert torch.isfinite(grad).all() and grad.abs().sum(0).min()>0
