from dataclasses import replace

import pytest
import torch

from nanochat.reversed_affine_writes import initial_state, write
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_ordered_compositions_and_gradients(gpu):
    embedding = torch.randn(2, 3, 12, device='cuda', dtype=torch.float64, requires_grad=True)
    force = torch.randn(5, *embedding.shape, device='cuda', dtype=embedding.dtype, requires_grad=True)
    scales = (.85 + .3*torch.rand(5, 2, 3, 2, 1, device='cuda', dtype=embedding.dtype)).requires_grad_()
    blends = torch.rand_like(scales, requires_grad=True)
    state = initial_state(embedding, 2)
    start = embedding.unflatten(-1, (2, 6))
    for n in range(1, 6):
        state = write(state, force[n-1], scales[n-1], blends[n-1], 'both')
        def compose_explicitly(order):
            value = start
            for i in order:
                value = start + scales[i]*(value-start) + force[i].unflatten(-1, (2, 6))
            return value
        forward = compose_explicitly(range(n))
        backward = compose_explicitly(reversed(range(n)))
        target = torch.lerp(forward, backward, blends[n-1]).flatten(-2)
        for got, ref in zip((state[0], state[2], state[3]), (target, forward.flatten(-2), backward.flatten(-2))):
            torch.testing.assert_close(got, ref)
    probe = torch.randn_like(target)
    def grads(y):
        return torch.autograd.grad((y*probe).sum(), (embedding, force, scales, blends), retain_graph=True)
    for got, ref in zip(grads(state[0]), grads(target)):
        torch.testing.assert_close(got, ref)
    neutral = initial_state(embedding, 2)
    for f, blend in zip(force, blends):
        neutral = write(neutral, f, torch.ones_like(blend), blend, 'both')
    torch.testing.assert_close(neutral[2], neutral[3], rtol=0, atol=0)
    torch.testing.assert_close(neutral[0], embedding+force.sum(0))


def test_backbone_and_decoder(gpu):
    cfg=ConnectionConfig(depth=3,width=128,heads=2,sequence_length=80,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,reversed_affine_writes=True,vanilla_value_embeddings=True)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,reversed_affine_writes=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    controls={id(b.affine_controls) for b in model.blocks}
    opt,_=optimizer_for(model)
    group=next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids=torch.randint(0,256,(2,41),device='cuda')
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected=model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.affine_controls' for i in range(cfg.depth)} and not unexpected
        for b in model.blocks:
            b.affine_controls.normal_(std=.25)
        full=model(ids)
        alt=ids.clone()
        alt[:,10:]=(alt[:,10:]+7)%256
        assert torch.equal(full[:,:10],model(alt)[:,:10])
        def cache(b):
            return KVCache(b,2,80,64,3,'cuda',torch.bfloat16)
        kv=cache(2)
        chunks=[model(ids[:,a:b].contiguous(),kv_cache=kv) for a,b in [(0,1),(1,7),(7,41)]]
        assert kv.get_pos()==41 and (torch.cat(chunks,1)-full).norm()<.025*full.norm()
        first=cache(1)
        model(ids[:1,:11].contiguous(),kv_cache=first)
        kv.reset();kv.prefill(first)
        suffix=model(ids[:,11:].contiguous(),kv_cache=kv)
        joint=model(torch.cat((ids[:1,:11].expand(2,-1),ids[:,11:]),1))[:,11:]
        assert (suffix-joint).norm()<.025*joint.norm()
        for mode in ('plain','chronological','reversed','equal'):
            for b in model.blocks:
                b.affine_mode=mode
            got=model(ids)
            assert not torch.equal(full,got)
            if mode=='plain':
                assert torch.equal(got,vanilla(ids))
        for b in model.blocks:
            b.affine_mode='both'
    loss=model(ids,(ids+11)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.affine_controls.grad.norm()>0 for b in model.blocks)
