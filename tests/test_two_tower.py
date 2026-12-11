import math

import torch

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig
from nanochat.packed_training import seed_all
from nanochat.two_tower import TwoTowerModel, SLOTS, WINDOW, _sparse_read, future_labels


def test_future_labels():
    row = torch.tensor([[0,10,11,0,20,21,22,23,24,25,26,27,28]], device='cuda')
    labels = future_labels(row[:,:-1], row[:,1:], 0).tolist()[0]
    assert labels[0] == [10,11,-1,-1,-1,-1,-1,-1]
    assert labels[2] == [-1]*8
    assert labels[3] == list(range(20,28))
    assert labels[-1] == [28]+[-1]*7


def test_sparse_attention_and_gradients_against_direct_reads():
    # A tail tile, the 256 boundary, private isolation, and a single joint denominator.
    seed_all(42)
    t, h, d = 261, 1, 32
    anchors = [0,1,17,127,128,255,256,260]
    for slots in (SLOTS,1):
        def tensor(*shape):
            return torch.randn(shape,device='cuda',dtype=torch.float32,requires_grad=True)
        q,k,v,pk,pv = tensor(1,t,slots,h,d),tensor(1,t,h,d),tensor(1,t,h,d),tensor(1,t,8,h,d),tensor(1,t,8,h,d)
        got = _sparse_read(q,k,v,pk,pv)[:,anchors]
        direct = []
        for i in anchors:
            first = max(0,i-WINDOW+1) if slots==8 else 0
            keys = torch.cat((k[:,first:i+1],pk[:,i]),1)
            values = torch.cat((v[:,first:i+1],pv[:,i]),1)
            scores = torch.einsum('bshd,bkhd->bhsk',q[:,i],keys)/math.sqrt(d)
            if slots==8:
                hidden = torch.ones(8,8,device='cuda',dtype=torch.bool).triu(1)
                scores[:,:,:,-8:] = scores[:,:,:,-8:].masked_fill(hidden,-torch.inf)
            direct.append(torch.einsum('bhsk,bkhd->bshd',scores.softmax(-1),values).flatten(-2))
        expected = torch.stack(direct,dim=1)
        torch.testing.assert_close(got,expected,atol=4e-4,rtol=5e-4)
        grad = torch.randn_like(expected)
        params=(q,k,v,pk,pv)
        got_grads = torch.autograd.grad(got,params,grad)
        ref_grads = torch.autograd.grad(expected,params,grad)
        for actual, target in zip(got_grads,ref_grads):
            torch.testing.assert_close(actual,target,atol=8e-4,rtol=.003)


def test_parallel_causality_and_incremental_cache():
    seed_all(42)
    configure_attention('fa2')
    c = ConnectionConfig(depth=4,width=64,heads=2,vocab_size=128,sequence_length=272,
                         streams=1,two_tower_lambda=1)
    model = TwoTowerModel(c).prepare().eval()
    with torch.no_grad():
        # Activate every residual path, including the temporary KV route.
        for block in (*model.blocks, model.lookahead):
            for proj in (block.attn.c_proj,block.mlp.c_proj):
                torch.nn.init.normal_(proj.weight,std=.05)
        torch.nn.init.normal_(model.lm_head.weight,std=.03)
        ids=torch.randint(0,128,(1,262),device='cuda')
        whole,z = model.features(ids)
        logits=model.readout(whole)
        for cut in (0,128,256):
            altered=ids.clone()
            altered[:,cut+1:] = (altered[:,cut+1:]+17)%128
            changed, private=model.features(altered)
            torch.testing.assert_close(model.readout(changed)[:,:cut+1],logits[:,:cut+1],rtol=0,atol=0)
            torch.testing.assert_close(private[:,:cut+1],z[:,:cut+1],rtol=0,atol=0)
        cache=model.new_cache(1)
        by_token=torch.cat([model(ids[:,i:i+1],kv_cache=cache) for i in range(ids.size(1))],dim=1)
        assert cache.get_pos()==ids.size(1) and cache.n_layers==model.trunk_layers+1
        rms=(by_token-logits).square().mean().sqrt()/logits.square().mean().sqrt()
        print('cache parity relative RMS',rms.item(),'max absolute',(logits-by_token).abs().max().item())
        assert rms.item()<.015
        torch.testing.assert_close(by_token,logits,atol=.022,rtol=.025)

    x,y=ids[:,:18],ids[:,1:19]
    labels=future_labels(x,y,0)
    ntp, losses=model.losses(x,y,labels)
    with torch.no_grad():
        _,z=model.features(x)
        expected=torch.nn.functional.cross_entropy(model.readout(z).reshape(-1,c.vocab_size),
                    labels.reshape(-1),reduction='none',ignore_index=-1).view_as(labels)
        torch.testing.assert_close(expected,losses,atol=.008,rtol=.003)
    paths=(model.offset_queries.weight, model.lookahead.attn.c_proj.weight,
           model.blocks[0].attn.c_q.weight,model.lm_head.weight)
    for loss in (ntp,losses.sum()/(labels>=0).sum()):
        gradients=torch.autograd.grad(loss,paths,retain_graph=True)
        assert all(g.isfinite().all() and g.abs().max()>0 for g in gradients)
