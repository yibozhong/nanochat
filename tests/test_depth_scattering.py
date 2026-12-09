from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.depth_scattering import write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_orthogonal_delivery_and_derivative(gpu):
    shape = (2, 7, 12)
    opts = dict(device='cuda', dtype=torch.float64, requires_grad=True)
    h, reserve, force, normalized = [torch.randn(shape, **opts) for _ in range(4)]
    controls = torch.randn(3, 5, **opts)
    args = (h, reserve, force, normalized, controls)
    centered = normalized.unflatten(-1, (3, 4))
    u = .5 + ((centered * controls[:, :4]).sum(-1) / 2 + controls[:, 4]).tanh()
    theta = 2 * u.atan()
    c, s = (fn().repeat_interleave(4, dim=-1) for fn in (theta.cos, theta.sin))
    weights = [torch.randn_like(h), torch.randn_like(h)]
    for mode in ('scatter', 'rotation', 'cut'):
        a, b = write(*args, mode)
        sign = -1 if mode == 'rotation' else 1
        first = h + c*force
        second = torch.zeros_like(reserve)
        if mode != 'cut':
            first = first + sign*s*reserve
            second = s*force - sign*c*reserve
            torch.testing.assert_close((a-h).square()+b.square(), force.square()+reserve.square())
        for actual, expected in ((a,first),(b,second)):
            torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
        def grad(x, y):
            loss = (x*weights[0]+y*weights[1]).sum()
            return torch.autograd.grad(loss,args,retain_graph=True,allow_unused=True)
        for got,want in zip(grad(a,b),grad(first,second)):
            if want is None:
                assert got is None
            else:
                torch.testing.assert_close(got,want,rtol=1e-10,atol=1e-10)


def test_initialization_controls_and_causal_inference(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,
                           vocab_size=256,streams=1,residual_projection_init='zero')
    vanilla = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,depth_scattering=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(model.get_parameter(name),p)
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in vanilla.parameters())
    assert extra == 2*cfg.depth*(cfg.width+2*cfg.heads) == model.scattering_controls.numel()
    assert not model.value_embeds
    ids,labels = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        alt = ids.clone()
        alt[:,8:] = (alt[:,8:]+17) % cfg.vocab_size
        assert torch.equal(full[:,:8],model(alt)[:,:8])
        cache = KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        pieces = [model(ids[:,i:j].contiguous(),kv_cache=cache) for i,j in ((0,3),(3,5),(5,16))]
        assert cache.get_pos()==16 and (torch.cat(pieces,dim=1)-full).norm()<.025*full.norm()
        for mode in ('cut','rotation'):
            for block in model.blocks:
                block.scattering_mode = mode
            assert not torch.equal(model(ids),full)
        for block in model.blocks:
            block.scattering_mode = 'scatter'
    loss = model(ids,labels)
    assert loss.isfinite()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    assert (model.scattering_controls.grad.square().sum(dim=(1,2))>0).all()
