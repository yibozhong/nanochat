from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.observation_residual import initial_state, observe
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_accumulated_least_squares_and_gradients(gpu):
    origin = torch.randn(3, 8, device='cuda', requires_grad=True)
    forces = torch.randn(5, 3, 8, device='cuda', requires_grad=True)
    state = initial_state(origin)
    mean = torch.stack(origin.double().chunk(2, -1), -1)
    eye = torch.eye(2, dtype=mean.dtype, device=mean.device)
    design = eye.expand(*mean.shape[:-1], 2, 2)
    targets = mean
    for force in forces:
        state = observe(state, force)
        f = torch.stack(force.double().chunk(2, -1), -1)
        length = (1 + f.square().sum(dim=-1, keepdim=True)).sqrt()
        normal = f / length
        measurement = (normal*mean).sum(dim=-1, keepdim=True) + length
        design = torch.cat((design, normal.unsqueeze(-2)), dim=-2)
        targets = torch.cat((targets, measurement), dim=-1)
        gram = design.transpose(-2,-1) @ design
        rhs = design.transpose(-2,-1) @ targets.unsqueeze(-1)
        mean = torch.linalg.solve(gram, rhs).squeeze(-1)
        reference = torch.cat(mean.unbind(-1), dim=-1)
        torch.testing.assert_close(state[0].double(), reference, atol=2e-6, rtol=1e-5)
    weight = torch.randn_like(origin)
    got = torch.autograd.grad((weight*state[0]).sum(), (origin, forces))
    want = torch.autograd.grad((weight*reference).sum(), (origin, forces))
    for value, target in zip(got, want):
        torch.testing.assert_close(value, target, atol=3e-6, rtol=2e-5)


def test_zero_writes_and_directional_precision(gpu):
    x = torch.zeros(1, 2, device='cuda')
    state = initial_state(x)
    zero = torch.zeros_like(x, requires_grad=True)
    mean, precision = observe(state, zero)
    assert torch.equal(mean,x) and torch.equal(precision,state[1])
    torch.testing.assert_close(torch.autograd.grad(mean.sum(), zero)[0], torch.ones_like(zero))
    # Identical means and equal total prior precision, with the evidence along
    # opposing axes. A subsequent (1,1) observation must separate the two.
    prior_x = (x, x.new_tensor([[2.,0.,0.]]))
    prior_y = (x, x.new_tensor([[0.,0.,2.]]))
    write = torch.ones_like(x)
    after_x, _ = observe(prior_x, write)
    after_y, _ = observe(prior_y, write)
    assert after_x[0,0] < after_x[0,1] and after_y[0,1] < after_y[0,0]
    torch.testing.assert_close(observe(prior_x,write,True)[0], observe(prior_y,write,True)[0])


def test_model_cache_causality_and_original_parameters(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,residual_projection_init='zero')
    base = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg,observation_residual=True), perturb=False)
    assert dict(base.named_parameters()).keys() == dict(model.named_parameters()).keys()
    assert all(torch.equal(p,model.get_parameter(n)) for n,p in base.named_parameters())
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids, gold = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),base(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        altered = ids.clone()
        altered[:,8:] = (altered[:,8:] + 17) % cfg.vocab_size
        assert torch.equal(model(altered)[:,:8],full[:,:8])
        cache = KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        decoded = torch.cat([model(ids[:,i:j].contiguous(),kv_cache=cache) for i,j in ((0,7),(7,8),(8,16))],1)
        assert cache.get_pos()==16 and (decoded-full).norm() < .025*full.norm()
    model(ids,gold).backward()
    for b in model.blocks:
        for p in (b.attn.c_proj.weight, b.mlp.c_proj.weight):
            assert torch.isfinite(p.grad).all() and p.grad.norm()>0
