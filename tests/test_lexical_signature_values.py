"""Compare the local group product to explicit matrices and cached causal inference."""
from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.lexical_signature import phrase_values
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_matrix_product_and_gradient(gpu):
    x = torch.randn(2,6,16,device='cuda',requires_grad=True)
    def element(row):
        # Matrix exponential in the upper-triangular 2+1+2 block representation.
        p,q,c = row[:2],row[2:4],row[4:].view(2,2)
        m = torch.eye(5,device=row.device)
        m[:2,2] = p
        m[2,3:] = q
        m[:2,3:] = c + .5*torch.outer(p,q)
        return m
    def logarithm(m):
        p,q = m[:2,2],m[2,3:]
        return torch.cat((p,q,(m[:2,3:]-.5*torch.outer(p,q)).flatten()))
    ref = []
    for batch in x:
        positions = []
        for t in range(len(batch)):
            blocks = []
            for group in range(2):
                m = torch.eye(5,device=x.device)
                for j in range(max(0,t-2),t+1):
                    row = batch[j,8*group:8*(group+1)]
                    m = m @ element(row * .5**(t-j))
                blocks.append(logarithm(m))
            positions.append(torch.cat(blocks))
        ref.append(torch.stack(positions))
    reference = torch.stack(ref)
    result = phrase_values(x)
    torch.testing.assert_close(result,reference,atol=2e-6,rtol=2e-5)
    assert torch.equal(result[:,0],x[:,0])
    probe = torch.randn_like(x)
    actual, = torch.autograd.grad((result*probe).sum(),x)
    expected, = torch.autograd.grad((reference*probe).sum(),x)
    torch.testing.assert_close(actual,expected,atol=5e-6,rtol=2e-5)


def test_value_tables_cache_and_gradient(gpu):
    cfg = ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                           streams=1,vanilla_value_embeddings=True)
    parent = make(cfg)
    seed_all(42)
    model = make(replace(cfg,lexical_signature_values=True))
    ids,targets = inputs()
    assert model_cost(cfg)['additional_parameters']==model_cost(model.config)['additional_parameters']
    with torch.no_grad():
        assert dict(parent.named_parameters()).keys()==dict(model.named_parameters()).keys()
        for name,p in parent.named_parameters():
            assert torch.equal(p,model.get_parameter(name)),name
        prediction = model(ids)
        original = parent(ids)
        assert torch.equal(prediction[:,:1],original[:,:1])
        assert not torch.equal(prediction[:,1:],original[:,1:])
        suffix = ids.clone()
        suffix[:,8:] = (suffix[:,8:]+1) % cfg.vocab_size
        assert torch.equal(prediction[:,:8],model(suffix)[:,:8])
        def cache():
            return KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        a,b = cache(),cache()
        first = model(ids[:,:1].contiguous(),kv_cache=a)
        b.prefill(a)
        second = model(ids[:,1:6].contiguous(),kv_cache=b)
        last = model(ids[:,6:].contiguous(),kv_cache=b)
        assert torch.equal(b.phrase_prefix,ids[:,-2:])
        assert (torch.cat((first,second,last),1)-prediction).norm()<.025*prediction.norm()
        b.reset()
        assert b.phrase_prefix is None and b.get_pos()==0
    opt,_ = optimizer_for(model)
    by_weight = {id(p):g for g in opt.param_groups for p in g['params']}
    model(ids,targets).backward()
    for table in model.value_embeds.values():
        assert by_weight[id(table.weight)]['name']=='attention_value_embeddings'
        assert torch.isfinite(table.weight.grad).all() and table.weight.grad.float().norm()>0
