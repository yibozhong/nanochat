"""Check explicit relative affine maps against fused-value factorization and cached decoding."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.lexical_affine import from_shared_frame, to_shared_frame, unpack_frame
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_pairwise_relative_transforms_and_gradients(gpu):
    torch.manual_seed(19)
    raw = torch.randn(1, 7, 12, device='cuda', requires_grad=True)
    value = torch.randn(1, 7, 1, 16, device='cuda', requires_grad=True)
    alpha = torch.randn(7, 7, device='cuda').tril().masked_fill(
        torch.ones(7, 7, device='cuda', dtype=torch.bool).triu(1), -torch.inf).softmax(1)
    frame = unpack_frame(raw, 1)
    shared = to_shared_frame(value, frame)
    actual = from_shared_frame(torch.einsum('ij,bjhd->bihd', alpha, shared), frame)
    x, y, tail = value.split((4, 4, 8), -1)
    shear, u, v = frame
    # Direct j -> i change of coordinates, explicitly expanded before taking the weighted mean.
    dx = u[:,None,:] - u[:,:,None]
    dy = v[:,None,:] - v[:,:,None]
    xy = torch.cat((x[:,None,:] + dx, y[:,None,:] + (shear[:,None,:]-shear[:,:,None])*x[:,None,:]
                    + dy - shear[:,:,None]*dx), -1)
    expected = torch.cat((torch.einsum('ij,bijhd->bihd', alpha, xy),
                          torch.einsum('ij,bjhd->bihd', alpha, tail)), -1)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad((actual*probe).sum(), (raw,value), retain_graph=True),
                    torch.autograd.grad((expected*probe).sum(), (raw,value))):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(from_shared_frame(shared, frame), value)


def test_causal_model_optimizer_and_cache(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    plain = make(cfg)
    seed_all(42)
    model = make(replace(cfg, lexical_affine_values=True))
    x, y = inputs()
    weight = model.lexical_frames.weight
    with torch.no_grad():
        for name, ref in plain.named_parameters():
            assert torch.equal(ref, model.get_parameter(name)), name
        assert torch.equal(model(x), plain(x))
        weight.normal_(std=.25)
        logits = model(x)
        assert not torch.equal(logits, plain(x))
        changed = x.clone()
        changed[:,8:] = (changed[:,8:]+1) % cfg.vocab_size
        assert torch.equal(model(changed)[:,:8], logits[:,:8])
        cache = KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        cached = torch.cat([model(x[:,:7].contiguous(),kv_cache=cache),
                            model(x[:,7:].contiguous(),kv_cache=cache)], 1)
        assert cache.get_pos() == x.size(1) and (cached-logits).norm() < .025*logits.norm()
    assert weight.numel() == model_cost(model.config)['additional_parameters']
    opt, _ = optimizer_for(model)
    groups = {id(p):g for g in opt.param_groups for p in g['params']}
    assert groups[id(weight)]['kind'] == 'adamw'
    assert groups[id(weight)]['initial_lr'] == .5*groups[id(model.wte.weight)]['initial_lr']
    assert groups[id(weight)]['weight_decay'] == .01
    model(x, y).backward()
    assert torch.isfinite(weight.grad).all()
    for component in weight.grad.view(cfg.vocab_size, cfg.heads,-1).chunk(3, dim=-1):
        assert component.float().norm() > 0
