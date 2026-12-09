from dataclasses import asdict, replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.gpt import GPTConfig, MLP
from nanochat.packed_training import seed_all
from test_momentum import gpu, make


def test_fold_and_divergence(gpu):
    layer = MLP(GPTConfig(n_embd=8)).cuda().double()
    layer.ffn_evidence_consumption = True
    k, v = layer.c_fc.weight, layer.c_proj.weight.T
    with torch.no_grad():
        v[0].copy_(k[0])
        v[1].copy_(-k[1])
        k[2].zero_()
        k[3].mul_(1e-12)
        v[3].copy_(k[3] * 1e12)
    w = layer.folded_value_weight(k.dtype).T
    dots = (k*w).sum(1)
    torch.testing.assert_close(dots, -(k*v).sum(1).abs())
    torch.testing.assert_close(w.norm(dim=1), v.norm(dim=1))
    torch.testing.assert_close(w[:2], -k[:2])
    torch.testing.assert_close(w[2], v[2])
    torch.testing.assert_close(w[3], -v[3])
    point = torch.randn(8, device='cuda', dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(layer, point)
    target = (2*(k@point).relu()*dots).sum()
    torch.testing.assert_close(jac.trace(), target)
    assert jac.trace()<0


def test_fold_gradient_and_representability(gpu):
    layer = MLP(GPTConfig(n_embd=8)).cuda().double()
    x = torch.randn(4,8,device='cuda',dtype=torch.float64)
    probe = torch.randn_like(x)
    layer.ffn_evidence_consumption = True
    k, v = layer.c_fc.weight, layer.c_proj.weight
    loss = (layer(x)*probe).sum()
    dk,dv = torch.autograd.grad(loss,(k,v))
    uk,uv = torch.randn_like(k),torch.randn_like(v)
    eps=1e-6
    with torch.no_grad():
        k0,v0=k.clone(),v.clone()
        outcomes=[]
        for sign in (1,-1):
            k.copy_(k0+sign*eps*uk)
            v.copy_(v0+sign*eps*uv)
            outcomes.append((layer(x)*probe).sum())
        torch.testing.assert_close((outcomes[0]-outcomes[1])/(2*eps),
                                   (dk*uk).sum()+(dv*uv).sum(),rtol=2e-6,atol=1e-8)
        k.copy_(k0)
        unit=k/k.norm(dim=1,keepdim=True)
        v.copy_((-unit).T)
        torch.testing.assert_close(layer.folded_value_weight(k.dtype),v)


def test_model_pair_cache_and_first_gradients(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                         streams=1,residual_projection_init='zero')
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,ffn_evidence_consumption=True),perturb=False)
    assert ConnectionConfig.from_checkpoint(asdict(model.config))==model.config
    assert not model.value_embeds and not vanilla.value_embeds
    assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in vanilla.parameters())
    assert model_cost(model.config)['estimated_training_flops']==model_cost(cfg)['estimated_training_flops']
    ids=torch.randint(0,256,(2,16),device='cuda')
    with torch.no_grad():
        for name,p in vanilla.named_parameters():
            assert torch.equal(model.get_parameter(name),p)
        assert torch.equal(model(ids),vanilla(ids))
    model(ids,(ids+1)%256).backward()
    assert all(b.mlp.c_proj.weight.grad.isfinite().all() and b.mlp.c_proj.weight.grad.abs().max()>0 for b in model.blocks)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.copy_(b.mlp.c_fc.weight.T*.25)
        full=model(ids)
        changed=ids.clone();changed[:,8:]=13
        assert torch.equal(model(changed)[:,:8],full[:,:8])
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        chunked=torch.cat([model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,7),(7,8),(8,16))],1)
        assert (chunked-full).norm()<.025*full.norm()
        for b in model.blocks:
            b.mlp.ffn_evidence_consumption=False
        assert not torch.equal(model(ids),full)
