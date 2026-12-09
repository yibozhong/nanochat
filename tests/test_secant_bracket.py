"""Test settlement against scalar root finding and an explicit orthogonal projector."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.secant_bracket import advance, initial_state
from test_momentum import gpu, inputs, make


def reference(anchor, displacement, slope, force, proposal, review):
    batch, width = anchor.shape
    groups = width//8
    h = anchor.double().reshape(batch, groups, 8)
    v = displacement.double().reshape_as(h)
    f = force.double().reshape_as(h)
    p = f/(f.square().mean(-1, keepdim=True)+0.0025).sqrt()
    def coeff(weights):
        return ((p*weights[..., :-1].double()).sum(-1)/8**0.5+weights[..., -1].double()).sigmoid()
    a = slope.double().flatten(-2) + 1e-6
    projected = (p*v).sum(-1)/8
    b = 4*coeff(review)*projected
    # Find the signed linear interpolant's root where the interval brackets it.
    t = a / (a - b.clamp(max=0))
    interpolated = torch.lerp(h, h+v, t[..., None])
    def same_radius(x, origin):
        norm = lambda z: (z.square().sum((-1,-2),keepdim=True)+width*1e-12).sqrt()
        return x*(norm(origin)/norm(x))
    accepted = same_radius(interpolated, h)
    projector = torch.eye(8, device='cuda', dtype=torch.double) - (
        v.unsqueeze(-1)*v.unsqueeze(-2) / v.square().sum(-1,keepdim=True).clamp_min(8e-8).unsqueeze(-1))
    free = torch.where((b<0)[...,None], (projector@p.unsqueeze(-1)).squeeze(-1), p)
    next_v = (0.5*coeff(proposal))[..., None]*free
    trial = same_radius(accepted+next_v, accepted)
    return trial.flatten(-2), accepted.flatten(-2), next_v.flatten(-2), (next_v*free).mean(-1,keepdim=True)


def test_dense_projection_root_and_derivatives(gpu):
    shape = (7,32)
    anchor, v, force = (torch.randn(*shape, device='cuda').requires_grad_() for _ in range(3))
    slope = torch.rand(7,4,1,device='cuda').add(.1).requires_grad_()
    proposal, review = (torch.randn(4,9,device='cuda').requires_grad_() for _ in range(2))
    state = (anchor, anchor, v, slope)
    actual = advance(state, force, proposal, review)
    oracle = reference(anchor,v,slope,force,proposal,review)
    args = (anchor,v,slope,force,proposal,review)
    probes = [torch.randn_like(z) for z in actual]
    for got,want in zip(actual,oracle):
        torch.testing.assert_close(got.double(),want,rtol=2e-5,atol=3e-6)
    def loss(items):
        return sum((z*g).sum() for z,g in zip(items,probes))
    for got,want in zip(torch.autograd.grad(loss(actual),args),torch.autograd.grad(loss(oracle),args)):
        torch.testing.assert_close(got,want,rtol=3e-4,atol=8e-6)


def test_aligned_reversed_orthogonal_and_zero(gpu):
    h = torch.full((1,8), 1., device='cuda')
    controls = torch.zeros(1,9,device='cuda')
    a,b = torch.eye(8,device='cuda')[:2].split(1)
    start = initial_state(h)
    assert torch.equal(advance(start,torch.zeros_like(a),controls,None)[0],h)
    prev = advance(start,a,controls,None)
    aligned = advance(prev,a,controls,controls)
    assert torch.equal(aligned[1],prev[0])
    ortho = advance(prev,b,controls,controls)
    torch.testing.assert_close(ortho[1],prev[0])
    reverse = advance(prev,-a,controls,controls)
    torch.testing.assert_close(reverse[2],torch.zeros_like(a),atol=2e-6,rtol=0)
    # Opposite endpoint response, twice the calibrated original slope, gives ~1/3.
    interp = h+prev[2]/3
    torch.testing.assert_close(reverse[0], interp*h.norm()/interp.norm(),atol=3e-6,rtol=3e-6)


def test_decoder_backbone_cache_causality_and_parameters(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    parent=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,secant_bracket=True),perturb=False)
    ids,labels=inputs()
    with torch.no_grad():
        for name,value in parent.named_parameters():
            assert torch.equal(model.get_parameter(name),value)
        assert torch.equal(model(ids),parent(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        model.secant_proposals.normal_(std=.12)
        model.secant_reviews.normal_(std=.12)
        logits=model(ids)
        changed=ids.clone()
        changed[:,8:] = (changed[:,8:]+13)%cfg.vocab_size
        assert torch.equal(model(changed)[:,:8],logits[:,:8])
        cache=KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded=torch.cat([model(ids[:,lo:hi].contiguous(),kv_cache=cache)
                           for lo,hi in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==ids.size(1) and (decoded-logits).norm()<.025*logits.norm()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    extra=sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())
    assert model_cost(model.config)['additional_parameters']==extra==(4*cfg.depth-1)*(cfg.width+cfg.width//8)
    opt,_=optimizer_for(model)
    model(ids,labels).backward()
    for p in (model.secant_proposals,model.secant_reviews):
        group, = [g for g in opt.param_groups if any(a is p for a in g['params'])]
        assert group['kind']=='adamw' and group['weight_decay']==0
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum((-2,-1)).min()>0


def test_fused_tiles_and_bfloat16_vjps(gpu):
    from nanochat.secant_bracket import reference_advance
    for dtype in (torch.float32, torch.bfloat16):
        for review_enabled in (False, True):
            # Non-power-of-two width and a partial token tile exercise masks.
            h, v, f = [torch.randn(13, 72, device='cuda', dtype=dtype).requires_grad_() for _ in range(3)]
            a = torch.rand(13, 9, 1, device='cuda').add(.1).requires_grad_()
            proposal, review = [torch.randn(9, 9, device='cuda').mul(.2).requires_grad_() for _ in range(2)]
            q = review if review_enabled else None
            args = (h, v, a, f, proposal, review) if review_enabled else (h, f, proposal)
            state = (h, h, v, a)
            got = advance(state, f, proposal, q)
            want = reference_advance(state, f, proposal, q)
            atol, rtol = (8e-6, 4e-5) if dtype == torch.float32 else (.015, .015)
            for x, y in zip(got, want):
                torch.testing.assert_close(x.float(), y.float(), atol=atol, rtol=rtol)
            upstream = [torch.randn_like(x) for x in got]
            def vjp(items):
                return torch.autograd.grad(sum((x.float()*g.float()).sum() for x,g in zip(items,upstream)), args)
            for x, y in zip(vjp(got), vjp(want)):
                if dtype == torch.float32:
                    torch.testing.assert_close(x, y, atol=1e-5, rtol=8e-5)
                else:
                    assert (x.float()-y.float()).norm() <= .025*y.float().norm()+1e-6
