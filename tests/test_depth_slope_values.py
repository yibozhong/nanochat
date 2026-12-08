"""Check the derivative exposed to attention and its causal model path."""
import math
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_regression import DepthRead, DepthSite, lexical_prior
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_slope_is_derivative_of_depth_read(gpu):
    width, groups = 12, 3
    parts = torch.randn(4,2,5,width,device='cuda',requires_grad=True)
    embedding, lexical, *updates = parts.unbind()
    state = lexical_prior(embedding, lexical, groups)
    per_group = width//groups
    for index,update in enumerate(updates):
        site = DepthSite(width,groups,index,len(updates)).cuda()
        controls = torch.randn(groups,2*per_group+1,device='cuda')
        state = site.write(state,update,controls)
    reader = DepthRead(width,groups,len(parts)).cuda()
    controls = torch.zeros(groups,per_group+1,device='cuda')
    intercept,slope = reader(state,controls,return_slope=True)
    torch.testing.assert_close(intercept,state[0])
    high,low = controls.clone(),controls.clone()
    high[:,-1] = math.atanh(.125)
    low[:,-1] = -math.atanh(.125)
    difference = 4*(reader(state,high)-reader(state,low))
    torch.testing.assert_close(slope,difference,atol=3e-6,rtol=2e-5)
    probe = torch.randn_like(slope)
    actual, = torch.autograd.grad((slope*probe).sum(),parts,retain_graph=True)
    expected, = torch.autograd.grad((difference*probe).sum(),parts)
    torch.testing.assert_close(actual,expected,atol=4e-6,rtol=3e-5)


def test_value_path_causality_cache_and_optimizer(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,depth_regression=True)
    parent = make(cfg)
    seed_all(42)
    model = make(replace(cfg,depth_slope_values=True))
    ids,labels = inputs()
    with torch.no_grad():
        for name,ref in parent.named_parameters():
            assert torch.equal(ref,model.get_parameter(name)),name
        reference = parent(ids)
        model.depth_value_gains.zero_()
        assert torch.equal(model(ids),reference)
        model.depth_value_gains.fill_(.5)
        active = model(ids)
        assert not torch.equal(active,reference)
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+11) % cfg.vocab_size
        assert torch.equal(active[:,:8],model(changed)[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        chunks = torch.cat([model(ids[:,:7].contiguous(),kv_cache=cache),
                            model(ids[:,7:].contiguous(),kv_cache=cache)],1)
        assert cache.get_pos()==ids.size(1) and (chunks-active).norm() < .025*active.norm()
    extra = model_cost(model.config)['additional_parameters']-model_cost(cfg)['additional_parameters']
    assert extra==2*cfg.width==model.depth_value_gains.numel()
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())==extra
    opt,_ = optimizer_for(model)
    groups = {id(p):group for group in opt.param_groups for p in group['params']}
    assert groups[id(model.depth_value_gains)] is groups[id(model.depth_controls)]
    model(ids,labels).backward()
    for p in (model.depth_value_gains,model.depth_slope.weight):
        assert torch.isfinite(p.grad).all() and p.grad.float().norm()>0
    assert model.depth_value_gains.grad.norm(dim=1).min()>0
