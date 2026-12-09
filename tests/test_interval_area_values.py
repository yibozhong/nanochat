from dataclasses import replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.interval_area_values import decode_values, encode_values
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_explicit_interval_areas_and_gradients(gpu):
    t = 7
    v = torch.randn(2, t, 3, 8, device='cuda', dtype=torch.float64, requires_grad=True)
    logits = torch.randn(3, 2, device=v.device, dtype=v.dtype, requires_grad=True)
    scores = torch.randn(2, 3, t, t, device=v.device, dtype=v.dtype, requires_grad=True)
    p = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    def mix(x):
        return torch.einsum('bhij,bjhd->bihd', p, x)
    def fast(x):
        send, state = encode_values(x, logits, 'polygon')
        return decode_values(mix(send), state)
    a, b, c, d = v.chunk(4, -1)
    def explicit(i, j):
        # Triangulate the interval with the first vertex as origin.
        area = torch.zeros_like(a[:, j])
        for k in range(j+1, i):
            area = area + ((a[:, k]-a[:, j])*(b[:, k+1]-b[:, j])
                         - (b[:, k]-b[:, j])*(a[:, k+1]-a[:, j]))/2
        return area
    ref = []
    for i in range(t):
        mean_area = sum(p[:, :, i, j, None]*explicit(i,j) for j in range(i+1))
        ref.append(mean_area)
    mean_a, mean_b, mean_c, mean_d = mix(v).chunk(4,-1)
    expected = torch.cat((mean_a,mean_b,mean_c+logits.tanh()*torch.stack(ref,1)/32,mean_d),-1)
    got = fast(v)
    torch.testing.assert_close(got, expected)
    vjp = torch.randn_like(v)
    def grad(x):
        return torch.autograd.grad((x*vjp).sum(),(v,logits,scores),retain_graph=True)
    for actual, reference in zip(grad(got),grad(expected)):
        torch.testing.assert_close(actual,reference)
    translated = torch.cat((a+2.5,b-.75,c,d), -1)
    torch.testing.assert_close(fast(translated)-mix(translated), got-mix(v))
    # Identical endpoints and interior points, different order.
    square = v.new_tensor([[0,0,0,0],[1,0,0,0],[1,1,0,0],[0,1,0,0],[0,0,0,0]])[None,:,None,:]
    for direction, points in [(1,square),(-1,square.flip(1))]:
        raw = logits.new_ones(1,1)
        send,state = encode_values(points,raw,'polygon')
        out = decode_values(send[:,:1].expand_as(points),state)
        torch.testing.assert_close(out[0,-1,0,2],(direction*raw.tanh()/32).squeeze())


def test_protocol_and_chunked_decoder(gpu):
    cfg = ConnectionConfig(depth=3,width=128,heads=2,sequence_length=112,
                           vocab_size=256,streams=1,residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,interval_area_values=True,vanilla_value_embeddings=True)
    vanilla = make(cfg,perturb=False)
    seed_all(42)
    model = make(replace(cfg,interval_area_values=True),perturb=False)
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    opt,_ = optimizer_for(model)
    controls = {id(b.attn.area_logits) for b in model.blocks}
    group = next(g for g in opt.param_groups if any(id(p) in controls for p in g['params']))
    assert group['kind']=='adamw' and group['weight_decay']==0 and {id(p) for p in group['params']}==controls
    ids = torch.randint(0,256,(2,57),device='cuda')
    def new_cache(batch):
        return KVCache(batch,2,112,64,cfg.depth,'cuda',torch.bfloat16)
    with torch.no_grad():
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        missing,unexpected = model.load_state_dict(vanilla.state_dict(),strict=False)
        assert set(missing)=={f'blocks.{i}.attn.area_logits' for i in range(cfg.depth)} and not unexpected
        assert torch.equal(model(ids),vanilla(ids))
        for b in model.blocks:
            b.attn.area_logits.fill_(.75)
        full = model(ids)
        changed = ids.clone()
        changed[:,13:] = (changed[:,13:]+1)%256
        assert torch.equal(full[:,:13],model(changed)[:,:13])
        cache = new_cache(2)
        chunks = [model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,1),(1,3),(3,19),(19,57))]
        assert cache.get_pos()==57
        assert all(cache.interval_area_history[i].shape==(2,2,48) for i in range(cfg.depth))
        assert (torch.cat(chunks,1)-full).norm()<.025*full.norm()
        first = new_cache(1)
        model(ids[:1,:18].contiguous(),kv_cache=first)
        cache.reset()
        assert not cache.interval_area_history
        cache.prefill(first)
        joint = torch.cat((ids[:1,:18].expand(2,-1),ids[:,18:]),dim=1)
        got = model(ids[:,18:].contiguous(),kv_cache=cache)
        want = model(joint)[:,18:]
        assert (got-want).norm()<.025*want.norm() and first.get_pos()==18
        for mode in ('endpoints','reverse','plain'):
            for b in model.blocks:
                b.attn.interval_area_mode = mode
            output = model(ids)
            assert not torch.equal(output,full)
            if mode=='plain':
                assert torch.equal(output,vanilla(ids))
        for b in model.blocks:
            b.attn.interval_area_mode = 'polygon'
    loss = model(ids,(ids+7)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.attn.area_logits.grad.norm()>0 for b in model.blocks)
