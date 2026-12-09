from dataclasses import replace

import pytest
import torch

from nanochat.causal_shear_ffn import shear
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_causal_change_of_coordinates(gpu):
    x = torch.randn(2, 13, 8, device='cuda', dtype=torch.float64, requires_grad=True)
    gain = torch.linspace(-.8,.7,4, device='cuda', dtype=x.dtype, requires_grad=True)
    for swap in (False, True):
        for lag in (1,4,8):
            source = list(range(4,8)) if swap else list(range(4))
            target = list(range(4)) if swap else list(range(4,8))
            n = x.size(1)*x.size(2)
            matrix = torch.eye(n, device=x.device, dtype=x.dtype)
            for i in range(lag,x.size(1)):
                for channel,(s,t) in enumerate(zip(source,target)):
                    matrix[i*8+t,(i-lag)*8+s] = gain[channel]
            coords, _ = shear(x,gain,lag,swap)
            ref = (x.flatten(1) @ matrix.T).reshape_as(x)
            torch.testing.assert_close(coords,ref)
            torch.testing.assert_close(shear(coords,-gain,lag,swap)[0],x)
            # Solve the independent dense system after a nonlinear local branch.
            output = x + shear(coords.tanh(),-gain,lag,swap)[0]
            reference = torch.linalg.solve_triangular(matrix,(ref+ref.tanh()).flatten(1).T,
                                                      upper=False,unitriangular=True).T.reshape_as(x)
            torch.testing.assert_close(output,reference)
            v = torch.randn_like(x)
            def gradients(y):
                return torch.autograd.grad((y*v).sum(), (x,gain), retain_graph=True)
            for got,want in zip(gradients(output),gradients(reference)):
                torch.testing.assert_close(got,want)
            # Scalar pointwise linear writes commute with this change of coordinates.
            torch.testing.assert_close(shear(.7*coords,-gain,lag,swap)[0],.7*x)


def test_protocol_and_chunked_decoder(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=112,
                           vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,causal_shear_ffn=True,vanilla_value_embeddings=True)
    vanilla = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,causal_shear_ffn=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    opt,_ = optimizer_for(model)
    controls = {id(b.shear_logits) for b in model.blocks}
    group = next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids = torch.randint(0,256,(2,49),device='cuda')
    def new_cache(batch):
        return KVCache(batch,2,112,64,4,'cuda',torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected = model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.shear_logits' for i in range(cfg.depth)} and not unexpected
        full = model(ids)
        changed = ids.clone()
        changed[:,13:] = (changed[:,13:]+1)%256
        assert torch.equal(full[:,:13],model(changed)[:,:13])
        cache = new_cache(2)
        chunks = [model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,1),(1,3),(3,12),(12,49))]
        assert cache.get_pos()==49
        assert all(cache.shear_history[i].shape==(2,1<<(i%4),cfg.width) for i in range(cfg.depth))
        assert (torch.cat(chunks,1)-full).norm()<.025*full.norm()
        first = new_cache(1)
        model(ids[:1,:18].contiguous(),kv_cache=first)
        cache.reset()
        assert not cache.shear_history
        cache.prefill(first)
        joint = torch.cat((ids[:1,:18].expand(2,-1),ids[:,18:]),dim=1)
        got = model(ids[:,18:].contiguous(),kv_cache=cache)
        want = model(joint)[:,18:]
        assert (got-want).norm()<.025*want.norm() and first.get_pos()==18
        for mode in ('read_only','same_sign','plain'):
            for b in model.blocks:
                b.shear_mode = mode
            y = model(ids)
            assert not torch.equal(y,full)
            if mode=='plain':
                assert torch.equal(y,vanilla(ids))
        for b in model.blocks:
            b.shear_mode = 'conjugate'
    loss = model(ids,(ids+7)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.shear_logits.grad.norm()>0 for b in model.blocks)
