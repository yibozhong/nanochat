"""Check streaming residual regression against an explicit fit and a cached language model."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_regression import DepthRead, DepthSite, lexical_prior, score
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_explicit_ridge_solution_and_gradients(gpu):
    width, groups, count = 8, 2, 4
    layers = [DepthSite(width, groups, i, count).cuda() for i in range(count)]
    reader = DepthRead(width, groups, count+2).cuda()
    dim = width//groups
    routers = [torch.randn(groups,2*dim+1,device='cuda',requires_grad=True) for _ in layers]
    read_control = torch.randn(groups,dim+1,device='cuda',requires_grad=True)
    parts = [torch.randn(1,3,width,device='cuda',requires_grad=True) for i in range(count+2)]
    embedding, slope, *updates = parts
    state = lexical_prior(embedding,slope,groups)
    coords = [torch.full_like(state[2],z) for z in (-1.,1.)]
    values = [(embedding-slope)/2,(embedding+slope)/2]
    for site, update, control in zip(layers,updates,routers):
        coords.append(site.anchor + .25 * score(update,control[:,dim+1:]).tanh())
        values.append(update)
        state = site.write(state,update,control)
    actual = reader(state,read_control)
    coord = torch.stack(coords,dim=-2)
    design = torch.cat([torch.ones_like(coord),coord],-1)
    obs = torch.stack([v.unflatten(-1,(groups,-1)) for v in values], -2)
    n = len(values)
    normal = design.mT @ design + torch.diag(torch.tensor([0.,n*.25],device='cuda'))
    beta = torch.linalg.solve(normal, design.mT @ obs)
    z = coord.mean(-2) + (score(sum(values), read_control[:,:dim]) + read_control[:,dim:]).tanh()
    ref = n*(beta[...,0,:] + z*beta[...,1,:]).flatten(-2)
    torch.testing.assert_close(actual,ref,rtol=2e-5,atol=2e-6)
    probe = torch.randn_like(ref)
    weights = (*parts,read_control,routers[2])
    grads = torch.autograd.grad((actual*probe).sum(),weights,retain_graph=True)
    reference_grads = torch.autograd.grad((ref*probe).sum(),weights)
    for g,expected in zip(grads,reference_grads):
        torch.testing.assert_close(g,expected,rtol=2e-4,atol=5e-6)


def test_initial_identity_causality_gradients_and_cache(gpu):
    cfg = ConnectionConfig(depth=3,width=128,heads=2,sequence_length=32,vocab_size=256,streams=1)
    base = make(cfg)
    seed_all(42)
    model = make(replace(cfg,depth_regression=True))
    ids, targets = inputs()
    with torch.no_grad():
        for name,ref in base.named_parameters():
            assert torch.equal(ref,model.get_parameter(name)), name
        assert torch.equal(model(ids),base(ids))
        for name,weight in model.named_parameters():
            if name == 'depth_controls':
                weight.normal_(std=.15)
        active = model(ids)
        assert not torch.equal(active,base(ids))
        suffix = ids.clone()
        suffix[:,8:] = (suffix[:,8:]+3) % cfg.vocab_size
        assert torch.equal(active[:,:8], model(suffix)[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunks = torch.cat([model(ids[:,:8].contiguous(),kv_cache=cache),
                            model(ids[:,8:].contiguous(),kv_cache=cache)],1)
        assert cache.get_pos()==ids.size(1) and (active-chunks).norm() < .025*active.norm()
    expected = model_cost(model.config)['additional_parameters']
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters())==expected
    opt,_ = optimizer_for(model)
    groups = {id(p):g for g in opt.param_groups for p in g['params']}
    assert groups[id(model.depth_slope.weight)] is groups[id(model.wte.weight)]
    model(ids, targets).backward()
    for name,weight in model.named_parameters():
        if name == 'depth_controls' or name.startswith('depth_slope.'):
            assert torch.isfinite(weight.grad).all() and weight.grad.float().norm()>0, name
            if not name.startswith('depth_slope.'):
                assert groups[id(weight)]['kind']=='adamw' and groups[id(weight)]['weight_decay']==0
    for grad in model.depth_controls.grad.split(model.depth_control_sizes, dim=-1):
        assert grad.norm() > 0
