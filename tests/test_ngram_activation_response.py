"""Check the lexical address, anchored response, optimizer and causal cache."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.ngram_response import addresses, centered_response
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_hash_and_activation_reference(gpu):
    ids = torch.tensor([[0,1,2,1,3,1,2,1],[51,3,0,19,10,3,0,19]], device='cuda')
    p, present2, t, present3 = addresses(ids,256,2039)
    def row(k, m):
        integer = ((k ^ (k>>23))*m) & ((1<<64)-1)
        return ((integer ^ (integer>>32)) & 0x7fffffff) % 2039
    for i,seq in enumerate(ids.tolist()):
        for j,token in enumerate(seq):
            assert bool(present2[i,j]) == (j>=1) and bool(present3[i,j]) == (j>=2)
            if j>=1:
                pair = 256*seq[j-1]+token
                assert p[i,j].item()==row(pair,0x2127599BF4325C37)
            if j>=2:
                triple = 256**2*seq[j-2]+pair
                assert t[i,j].item()==row(triple,0x2545F4914F6CDD1D)
    a = torch.tensor([-2.,-.5,.4,1.,2.],device='cuda',requires_grad=True)
    shift = torch.tensor([1.,2.,-1.,-1.,.5],device='cuda',requires_grad=True)
    b = 1.5*(shift/1.5).tanh()
    # Integrate the derivative 2*max(u+b,0), explicitly clipping the crossing.
    ref = (a+b).clamp_min(0).square() - b.clamp_min(0).square()
    y = centered_response(a,shift)
    torch.testing.assert_close(y,ref)
    da,ds = torch.autograd.grad(y.sum(),(a,shift))
    torch.testing.assert_close(da,2*(a+b).clamp_min(0))
    torch.testing.assert_close(ds,(2*(a+b).clamp_min(0)-2*b.clamp_min(0))*(1-(shift/1.5).tanh().square()))
    assert torch.equal(centered_response(torch.zeros_like(a),shift),torch.zeros_like(a))
    assert torch.equal(centered_response(a,torch.zeros_like(shift)),torch.relu(a).square())


def test_paired_model_and_cached_lookup(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,streams=1)
    plain = make(cfg)
    seed_all(42)
    model = make(replace(cfg,ngram_activation_response=True))
    ids,labels = inputs()
    with torch.no_grad():
        for name,ref in plain.named_parameters():
            assert torch.equal(ref,model.get_parameter(name)),name
        assert torch.equal(plain(ids),model(ids))
        for table in (model.ngram_memory.pair,model.ngram_memory.triple):
            table.weight.normal_(std=.25)
        active = model(ids)
        assert not torch.equal(active,plain(ids))
        changed = ids.clone()
        changed[:,8:] = (changed[:,8:]+13) % cfg.vocab_size
        assert torch.equal(model(changed)[:,:8],active[:,:8])
        def cache():
            return KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        first,restored = cache(),cache()
        prefix = model(ids[:,:1].contiguous(),kv_cache=first)
        restored.prefill(first)
        middle = model(ids[:,1:7].contiguous(),kv_cache=restored)
        last = model(ids[:,7:].contiguous(),kv_cache=restored)
        assert torch.equal(restored.ngram_prefix,ids[:,-2:])
        prediction = torch.cat((prefix,middle,last),1)
        assert (prediction-active).norm() < .025*active.norm()
        restored.reset()
        assert restored.ngram_prefix is None and restored.get_pos()==0
    expected = model_cost(model.config)['additional_parameters']
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in plain.parameters())==expected
    opt,_ = optimizer_for(model)
    groups = {id(p):g for g in opt.param_groups for p in g['params']}
    model(ids,labels).backward()
    for name,p in model.named_parameters():
        if 'ngram' in name:
            assert torch.isfinite(p.grad).all() and p.grad.float().norm()>0,name
            group = groups[id(p)]
            if name.startswith('ngram_memory.'):
                assert group['kind']=='adamw' and group['initial_lr']==.5*groups[id(model.wte.weight)]['initial_lr']
            else:
                assert group['kind']=='muon'
