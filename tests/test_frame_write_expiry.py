from dataclasses import replace
import math

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.frame_write_expiry import read, write
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_explicit_lifetimes_dense_rotation_and_gradients(gpu):
    """Enumerate individual writes, including the last read of a four-step message."""
    def sample(*shape):
        return torch.randn(*shape, device='cuda', requires_grad=True)
    width, groups, steps = 8, 2, 7
    h, t = sample(2, width), sample(2, width)
    forces = sample(steps, 2, width)
    frame = sample(steps, 3)
    routing = sample(steps, groups, 2, width//groups + 1)
    gains = sample(steps, 2, width)
    zero = torch.zeros_like(h)
    state = h, t, zero, zero, zero, zero
    axes = torch.stack((h,t), dim=-1).double()
    messages = []
    measured, oracle = [], []
    for k in range(steps):
        control = frame[k].double()
        term = axes[..., 0]*control[0].cos() + axes[..., 1]*control[0].sin()
        for end, value in messages:
            if k <= end:
                term = term + (1 + 2*gains[k, int(k < end)].double().tanh())*value
        measured.append(read(state, frame[k], gains[k] if k else None))
        oracle.append(term)
        state = write(state, forces[k], frame[k], routing[k])

        u = forces[k].double().unflatten(-1, (groups,-1))
        norm = (.25 + u.square().mean(-1,keepdim=True)).sqrt()
        w = routing[k].double()
        logits = torch.einsum('bgd,gkd->bgk', u/norm, w[..., :-1])/math.sqrt(width//groups) + w[..., -1]
        short, fraction = logits.sigmoid().unbind(-1)
        medium = (1-short)*fraction
        messages.extend([(k+1,(short[...,None]*u).flatten(-2)),(k+4,(medium[...,None]*u).flatten(-2))])
        perm = ((1-short-medium)[...,None]*u).flatten(-2)
        p = control[1].cos()*axes[..., 0] + control[1].sin()*axes[..., 1]
        scale = control[2].sigmoid()/(.05**2+forces[k].double().square().mean(-1,keepdim=True)).sqrt()
        part = (perm*scale).unsqueeze(-1)*p.unsqueeze(-2)/width
        generator = part-part.transpose(-1,-2)
        eye = torch.eye(width, device='cuda', dtype=torch.float64)
        axes = torch.linalg.solve(eye-generator, (eye+generator)@axes)
    measured.extend(state[:2])
    oracle.extend(axes.unbind(-1))
    got, ref = torch.stack(measured), torch.stack(oracle)
    torch.testing.assert_close(got.double(),ref,rtol=2e-5,atol=5e-6)
    variables = h,t,forces,frame,routing,gains
    probe = torch.randn_like(got)
    for actual, expected in zip(torch.autograd.grad((got*probe).sum(),variables),
                                torch.autograd.grad((ref*probe).sum(),variables)):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-5)


def test_model_geometry_cache_initialization_and_optimizer(gpu):
    cfg = ConnectionConfig(depth=3,width=128,heads=2,sequence_length=48,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg,frame_transport=True,writer_expiry=True,expiry_horizon_read=True),perturb=False)
    ids, targets = inputs()
    with torch.no_grad():
        assert all(torch.equal(p,model.get_parameter(n)) for n,p in vanilla.named_parameters())
        assert torch.equal(vanilla(ids),model(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        alt = ids.clone()
        alt[:,8:] = (alt[:,8:]+1)%cfg.vocab_size
        assert torch.equal(model(alt)[:,:8],full[:,:8])
        cache = KVCache(2,cfg.heads,48,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunked = torch.cat([model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,4),(4,7),(7,16))],1)
        assert cache.get_pos()==16 and (full-chunked).norm()<.025*full.norm()
    params = model.frame_controls,model.expiry_controls,model.horizon_gains
    expected = sum(p.numel() for p in params)
    assert model_cost(model.config)['additional_parameters']==expected
    assert expected==sum(p.numel() for p in model.parameters())-sum(p.numel() for p in vanilla.parameters())
    opt,_ = optimizer_for(model)
    group, = [g for g in opt.param_groups if any(p is model.frame_controls for p in g['params'])]
    assert group['kind']=='adamw' and {id(p) for p in group['params']}=={id(p) for p in params}
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    model(ids,targets).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0 for p in params)


def test_fused_write_matches_reference_and_backward(gpu):
    from nanochat.frame_write_expiry import write

    def sample(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device='cuda', dtype=dtype, requires_grad=True)

    # A partial final tile exercises masks in the cross-token parameter gradients.
    state = tuple(sample(3, 7, 128) for _ in range(6))
    for force in (sample(3,7,128), torch.zeros_like(state[0], requires_grad=True)):
        control, expiry = sample(3,dtype=torch.float32), sample(4,2,33,dtype=torch.float32)
        got = write(state, force, control, expiry, fused=True)
        ref = write(state, force, control, expiry)
        probes = tuple(torch.randn_like(p) for p in got)
        for lhs, rhs in zip(got,ref):
            torch.testing.assert_close(lhs,rhs,rtol=.008,atol=.008)
        variables = state[0],state[1],state[3],force,control,expiry
        dg = torch.autograd.grad(got,variables,probes)
        dr = torch.autograd.grad(ref,variables,probes)
        for lhs,rhs in zip(dg,dr):
            assert (lhs.float()-rhs.float()).norm() <= .007*rhs.float().norm() + 2e-5


def test_fused_normalized_read_and_derivatives(gpu):
    from nanochat.frame_write_expiry import normalized_read
    state = tuple(torch.randn(3,7,128,device='cuda',dtype=torch.bfloat16,requires_grad=True) for _ in range(6))
    control = torch.randn(3,device='cuda',requires_grad=True)
    gains = torch.randn(2,128,device='cuda',requires_grad=True)
    got,ref = (normalized_read(state,control,gains,fused=f) for f in (True,False))
    assert (got.float()-ref.float()).norm() < .006*ref.float().norm()
    dy = torch.randn_like(got)
    inputs = (*state,control,gains)
    for a,b in zip(torch.autograd.grad(got,inputs,dy),torch.autograd.grad(ref,inputs,dy)):
        assert (a.float()-b.float()).norm() < .009*b.float().norm()
