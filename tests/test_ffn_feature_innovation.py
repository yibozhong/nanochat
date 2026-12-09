from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.ffn_feature_innovation import innovation, responses
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_divergence_and_derivatives(gpu):
    seed_all(42)
    a = torch.randn(2, 7, 13, dtype=torch.float64, device='cuda', requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    expected = F.relu(b).square() - F.relu(a).square() - 2 * F.relu(a) * (b-a)
    observed = innovation(a, b)
    torch.testing.assert_close(observed, expected)
    weights = torch.randn_like(observed)
    for x,y in zip(torch.autograd.grad((weights*observed).sum(), (a,b)),
                   torch.autograd.grad((weights*expected).sum(), (a,b))):
        torch.testing.assert_close(x,y)
    assert (observed >= 0).all() and not innovation(b,b).any()
    assert innovation(a.new_tensor(1.), a.new_tensor(-1.)).item()==3
    assert innovation(a.new_tensor(-1.), a.new_tensor(1.)).item()==1
    z = torch.cat((a,b),-1)
    for mode in ('innovation','reverse','difference'):
        all_at_once = responses(z,None,mode)
        torch.testing.assert_close(all_at_once[:,:1],F.relu(z[:,:1]).square())
        head = responses(z[:,:3],None,mode)
        tail = responses(z[:,3:],b[:,2:3],mode)
        torch.testing.assert_close(torch.cat((head,tail),1),all_at_once)


def test_paired_model_chunking_and_prefix_fanout(gpu):
    cfg = ConnectionConfig(depth=3, width=128, heads=2, sequence_length=80,
                           vocab_size=256, streams=1, residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg,ffn_feature_innovation=True,vanilla_value_embeddings=True)
    seed_all(42)
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,ffn_feature_innovation=True),perturb=False)
    assert set(vanilla.state_dict())==set(model.state_dict())
    for name, p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    opt,_ = optimizer_for(model)
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in model.parameters() if p.requires_grad}
    ids=torch.randint(0,256,(2,41),device='cuda')
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for b in vanilla.blocks:
            b.attn.c_proj.weight.normal_(std=.025)
            b.mlp.c_proj.weight.normal_(std=.025)
        model.load_state_dict(vanilla.state_dict(),strict=True)
        full=model(ids)
        altered=ids.clone()
        altered[:,10:]=(altered[:,10:]+9)%256
        assert torch.equal(full[:,:10],model(altered)[:,:10])
        def cache(batch):
            return KVCache(batch,2,80,64,3,'cuda',torch.bfloat16)
        kv=cache(2)
        pieces=[model(ids[:,a:b].contiguous(),kv_cache=kv) for a,b in [(0,1),(1,7),(7,41)]]
        assert kv.get_pos()==41 and (torch.cat(pieces,1)-full).norm()<.025*full.norm()
        assert set(kv.feature_history)==set(range(3))
        assert all(x.shape==(2,1,256) for x in kv.feature_history.values())
        one=cache(1)
        model(ids[:1,:11].contiguous(),kv_cache=one)
        kv.reset()
        assert not kv.feature_history
        kv.prefill(one)
        suffix=model(ids[:,11:].contiguous(),kv_cache=kv)
        joint=model(torch.cat((ids[:1,:11].expand(2,-1),ids[:,11:]),1))[:,11:]
        assert (suffix-joint).norm()<.025*joint.norm()
        for mode in ('reverse','difference','plain'):
            for block in model.blocks:
                block.innovation_mode=mode
            changed=model(ids)
            assert not torch.equal(changed,full)
            if mode=='plain':
                assert torch.equal(changed,vanilla(ids))
        for block in model.blocks:
            block.innovation_mode='innovation'
    loss=model(ids,(ids+17)%256)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.mlp.c_fc.weight.grad[b.mlp.c_fc.weight.shape[0]//2:].norm()>0 for b in model.blocks)
