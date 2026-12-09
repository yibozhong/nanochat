from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.lexical_tangent_chart import chart_basis, chart_write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_fixed_plane_and_chart_against_polar_coordinates(gpu):
    e = torch.randn(5, 8, device='cuda', dtype=torch.float64, requires_grad=True)
    forces = torch.randn(3, 5, 8, device='cuda', dtype=torch.float64, requires_grad=True)
    radius = e.norm(dim=-1, keepdim=True)
    direction = e / radius
    displacement = torch.zeros_like(e)
    anchor = chart_basis(e)
    for count, f in enumerate(forces, 1):
        h, displacement = chart_write(anchor, displacement, f)
        # Independent orthogonal projector in ambient coordinates.
        eye = torch.eye(8, dtype=e.dtype, device='cuda')
        proj = eye - direction.unsqueeze(-1)*direction.unsqueeze(-2)
        total = (proj @ forces[:count].sum(0).unsqueeze(-1)).squeeze(-1)
        r = total.norm(dim=-1, keepdim=True)
        angle = 2*torch.atan(r/(2*radius))
        ref = radius * (direction*angle.cos() + total/r*angle.sin())
        torch.testing.assert_close(displacement, total)
        torch.testing.assert_close(h, ref)
        torch.testing.assert_close(h.norm(dim=-1, keepdim=True), radius)
    derivative = torch.randn_like(h)
    for actual, expected in zip(torch.autograd.grad(h, (e, forces), derivative),
                                torch.autograd.grad(ref, (e, forces), derivative)):
        torch.testing.assert_close(actual, expected)
    # From rest, all three charts have the same derivative, P_e.
    for mode in ('stereographic', 'hemisphere', 'exponential'):
        zeros = torch.zeros_like(e, requires_grad=True)
        initial, _ = chart_write(anchor, torch.zeros_like(e), zeros, mode)
        torch.testing.assert_close(initial, e)
        (grad,) = torch.autograd.grad(initial, zeros, derivative)
        torch.testing.assert_close(grad,(proj @ derivative.unsqueeze(-1)).squeeze(-1))
    zero_anchor = chart_basis(torch.zeros_like(e))
    h, v = chart_write(zero_anchor, torch.zeros_like(e), forces[0])
    torch.testing.assert_close(h, forces[0])
    torch.testing.assert_close(v, forces[0])


def test_lexical_chart_model_causality_cache_and_gradients(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,
                           vocab_size=256,streams=1,residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, lexical_tangent_chart=True), perturb=False)
    assert list(dict(model.named_parameters())) == list(dict(vanilla.named_parameters()))
    for n,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(n))
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids, labels = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        altered = ids.clone()
        altered[:,8:] = (altered[:,8:]+17) % cfg.vocab_size
        assert torch.equal(full[:,:8],model(altered)[:,:8])
        for mode in ('hemisphere','exponential'):
            model.chart_mode=mode
            scores=model(ids)
            assert torch.isfinite(scores).all() and not torch.equal(full,scores)
        model.chart_mode='stereographic'
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        cached=torch.cat([model(ids[:,i:j].contiguous(),kv_cache=cache)
                          for i,j in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==16 and (cached-full).norm()<.025*full.norm()
    loss=model(ids,labels)
    assert torch.isfinite(loss)
    loss.backward()
    for p in (model.wte.weight, model.blocks[0].attn.c_q.weight,model.blocks[-1].mlp.c_proj.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
