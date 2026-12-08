"""Compare the lexical observation to an independent two-parameter fit and run the real decoder."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_regression import DepthRead
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_lexical_constraint_matches_dense_fit_and_gradients(gpu):
    n, width = 7, 6
    writes = torch.randn(n, width, device='cuda', requires_grad=True)
    keys = torch.linspace(-.85, .65, n, device='cuda').requires_grad_()
    lexical = torch.randn(width, device='cuda', requires_grad=True)
    total = writes.sum(0)
    state = (total, (keys[:, None]*writes).sum(0),
             keys.sum().reshape(1, 1), keys.square().sum().reshape(1, 1))
    bias = torch.tensor(.3, device='cuda', requires_grad=True)
    controls = torch.cat((torch.zeros(width,device='cuda'), bias.reshape(1)))[None,:]
    reader = DepthRead(width, 1, n).cuda()
    read, slope = reader(state, controls, return_slope=True, observation=lexical)

    # Build all data rows, the ridge row and the lexical row explicitly.
    k = keys.double()
    design = torch.stack((torch.ones_like(k), k-k.mean()), dim=1)
    rows = torch.cat((design/n**.5, design.new_tensor([[0., .5], [1., 1.]])))
    targets = torch.cat((writes.double()*n**.5, torch.zeros_like(writes[:1]).double(),
                         (writes.double().sum(0) + lexical.double())[None,:]))
    fit = torch.linalg.solve(rows.T@rows, rows.T@targets)
    expected = fit[0] + bias.double().tanh()*fit[1]
    torch.testing.assert_close(read.double(), expected, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(slope.double(), fit[1], rtol=3e-5, atol=3e-6)
    read_probe, slope_probe = torch.randn_like(read), torch.randn_like(slope)
    variables = (writes,keys,lexical,bias)
    actual = torch.autograd.grad((read*read_probe + slope*slope_probe).sum(), variables)
    reference = torch.autograd.grad((expected*read_probe + fit[1]*slope_probe).sum(), variables)
    for left,right in zip(actual,reference):
        torch.testing.assert_close(left, right, atol=8e-6, rtol=3e-5)


def test_decoder_initialization_causality_cache_capacity_and_gradients(gpu):
    cfg = ConnectionConfig(depth=5,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,depth_regression=True,depth_slope_values=True,
                           residual_projection_init='zero')
    parent = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, lexical_depth_observation=True), perturb=False)
    ids, labels = inputs()
    with torch.no_grad():
        for name, reference in parent.named_parameters():
            assert torch.equal(reference,model.get_parameter(name)), name
        assert torch.equal(parent(ids),model(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        active = model(ids)
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+13) % cfg.vocab_size
        assert torch.equal(active[:,:8], model(changed)[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunks = torch.cat([model(ids[:,a:b].contiguous(),kv_cache=cache)
                            for a,b in ((0,7),(7,8),(8,16))], dim=1)
        assert cache.get_pos()==ids.size(1) and (chunks-active).norm() < .025*active.norm()
    extra = model_cost(model.config)['additional_parameters']-model_cost(cfg)['additional_parameters']
    assert extra==model.stage_observations.weight.numel()==2*cfg.width*cfg.vocab_size
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())==extra
    opt,_ = optimizer_for(model)
    groups = {id(p):group for group in opt.param_groups for p in group['params']}
    assert groups[id(model.stage_observations.weight)]['lr'] == .5*groups[id(model.depth_slope.weight)]['lr']
    model(ids,labels).backward()
    for weight in (model.stage_observations.weight, model.depth_slope.weight):
        grad = weight.grad.float().unflatten(-1,(-1,cfg.width))
        assert torch.isfinite(grad).all() and grad.abs().sum(dim=(0,2)).min()>0
