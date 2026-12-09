from dataclasses import replace
from itertools import product

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.parity_marginal_residual import parity_read, parity_write
from test_momentum import gpu, inputs, make


def enumerated(z, mode):
    fields = z.unflatten(-1, (-1, 4))
    scale = (1 + fields.square().mean(-1, keepdim=True)).sqrt()
    signs = torch.tensor(list(product((-1., 1.), repeat=4)), device=z.device, dtype=z.dtype)
    if mode != 'independent':
        signs = signs[signs.prod(-1) == (1 if mode == 'even' else -1)]
    energies = (fields / scale) @ signs.T
    return (scale * (energies.softmax(-1) @ signs)).flatten(-2)


def test_normalized_marginals_and_vjp_against_all_sign_configurations(gpu):
    raw = torch.randn(9, 16, device='cuda', dtype=torch.float64)
    raw[0].zero_()
    raw[1,::4] = 0
    raw[2] *= 300
    raw[3] *= .001
    z = raw.requires_grad_()
    cotangent = torch.randn_like(z)
    for mode in ('even', 'odd', 'independent'):
        value = parity_read(z, mode)
        ref = enumerated(z, mode)
        torch.testing.assert_close(value, ref, rtol=1e-10, atol=1e-10)
        actual = torch.autograd.grad(value, z, cotangent)[0]
        expected = torch.autograd.grad(ref, z, cotangent)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(actual[0], cotangent[0])
    clue = torch.tensor([[0.,1.,1.,1.]], device='cuda', dtype=torch.float64)
    assert parity_read(clue, 'even')[0,0] > 0 and parity_read(clue,'odd')[0,0] < 0
    assert parity_read(clue,'independent')[0,0] == 0
    embedding, updates = torch.randn_like(z), torch.randn_like(z)
    h, mem = parity_write(embedding,z,updates)
    torch.testing.assert_close(mem, z+updates)
    torch.testing.assert_close(h, embedding+enumerated(z+updates,'even'))


def test_matched_initialization_causal_cache_and_parameter_gradients(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32,
                           vocab_size=256, streams=1, residual_projection_init='zero')
    vanilla = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,parity_marginal_residual=True),perturb=False)
    assert dict(model.named_parameters()).keys()==dict(vanilla.named_parameters()).keys()
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids, labels = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        full = model(ids)
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+17) % cfg.vocab_size
        assert torch.equal(full[:,:8], model(changed)[:,:8])
        for mode in ('independent','odd'):
            model.parity_mode = mode
            logits = model(ids)
            assert torch.isfinite(logits).all() and not torch.equal(full,logits)
        model.parity_mode = 'even'
        cache = KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        cached = torch.cat([model(ids[:,i:j].contiguous(),kv_cache=cache)
                            for i,j in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==16 and (cached-full).norm()<.025*full.norm()
    loss = model(ids,labels)
    assert torch.isfinite(loss)
    loss.backward()
    for p in (model.wte.weight, model.blocks[0].attn.c_q.weight, model.blocks[-1].mlp.c_proj.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
