from dataclasses import replace
import math

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.residual_admission import advance, initial_state
from test_momentum import gpu, inputs, make


def replay_matrix_products(h, updates, dirs, gates):
    """Construct every transported write from the full list of FP64 matrices."""
    total = h.double().unflatten(-1, (-1,8))
    pieces = []
    for u, direction, ctrl in zip(updates,dirs,gates):
        u = u.double().reshape_as(total)
        total = total + u
        z = total/(total.square().mean(-1,keepdim=True)+1e-6).sqrt()
        q = direction[:,0].double()+direction[:,1].double()*z
        score = torch.einsum('bgi,goi->bgo',z,ctrl[...,:8].double())/math.sqrt(8.)+ctrl[...,8].double()
        rho,beta = score[...,0].sigmoid(),score[...,1].tanh()
        outer = q.unsqueeze(-1)*q.unsqueeze(-2)
        identity = torch.eye(8,dtype=torch.double,device=h.device)
        matrix = rho[...,None,None]*(identity-outer/(q.square().sum(-1)[...,None,None]+8*.0025))
        pieces.append(u)
        pieces = [(matrix@v.unsqueeze(-1)).squeeze(-1) for v in pieces]
    remaining = torch.stack(pieces).sum(0)
    return (total+beta[...,None]*remaining).flatten(-2),total.flatten(-2),remaining.flatten(-2)


def test_full_write_history_and_control_vjps(gpu):
    h = torch.randn(9,40,device='cuda').requires_grad_()
    updates = torch.randn(4,*h.shape,device='cuda').mul(.3).requires_grad_()
    directions = torch.randn(4,5,2,8,device='cuda').mul(.4).requires_grad_()
    gates = torch.randn(4,5,2,9,device='cuda').mul(.3).requires_grad_()
    state = initial_state(h)
    for u,d,g in zip(updates,directions,gates):
        state = advance(state,u,d,g)
    want = replay_matrix_products(h,updates,directions,gates)
    for a,b in zip(state,want):
        torch.testing.assert_close(a.double(),b,rtol=3e-5,atol=3e-6)
    probes = [torch.randn_like(x) for x in state]
    def gradients(xs):
        return torch.autograd.grad(sum((x*p).sum() for x,p in zip(xs,probes)),
                                   (h,updates,directions,gates))
    for got,ref in zip(gradients(state),gradients(want)):
        torch.testing.assert_close(got,ref,atol=1e-5,rtol=6e-5)


def test_conservation_contraction_and_order(gpu):
    h = torch.zeros(1,8,device='cuda')
    u = torch.tensor([[1.,-1.,0,0,0,0,0,0]],device='cuda')
    d1 = torch.zeros(1,2,8,device='cuda')
    d1[0,0,0] = 1
    d2 = d1.clone()
    d2[0,0,1] = 1
    gates = torch.zeros(1,2,9,device='cuda')
    gates[:,0,-1] = math.log(3)
    def two(first,second):
        x = advance(initial_state(h),u,first,gates)
        assert torch.equal(x[0],u) and torch.equal(x[1],u)
        y = advance(x,torch.zeros_like(u),second,gates)
        assert torch.equal(y[1],u) and torch.equal(y[0],u)
        assert y[2].norm() <= .750001*x[2].norm()
        torch.testing.assert_close((y[1]-y[2])+y[2],u)
        return y[2]
    assert (two(d1,d2)-two(d2,d1)).norm() > .1
    state = advance(initial_state(h),h,d1,gates)
    assert all(torch.equal(v,h) for v in state)


def test_decoder_cache_and_vocabulary_parameters(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,vocab_size=256,
                         streams=1,residual_projection_init='zero')
    base=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,residual_admission=True),perturb=False)
    ids,labels=inputs()
    with torch.no_grad():
        for name,p in base.named_parameters():
            assert torch.equal(p,model.get_parameter(name))
        assert torch.equal(model(ids),base(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        model.admission_gates.normal_(std=.2)
        model.admission_directions.normal_(std=.2)
        logits=model(ids)
        changed=ids.clone()
        changed[:,8:] = (changed[:,8:]+19)%cfg.vocab_size
        assert torch.equal(model(changed)[:,:8],logits[:,:8])
        cache=KVCache(2,cfg.heads,32,cfg.width//cfg.heads,cfg.depth,'cuda',torch.bfloat16)
        decoded=torch.cat([model(ids[:,lo:hi].contiguous(),kv_cache=cache) for lo,hi in ((0,7),(7,8),(8,16))],dim=1)
        assert cache.get_pos()==ids.size(1) and (logits-decoded).norm()<.025*logits.norm()
    extra=sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters())
    assert model_cost(model.config)['additional_parameters']==extra==2*cfg.depth*(4*cfg.width+2*(cfg.width//8))
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    opt,_=optimizer_for(model)
    model(ids,labels).backward()
    for ctrl in (model.admission_gates,model.admission_directions):
        group,=[g for g in opt.param_groups if any(p is ctrl for p in g['params'])]
        assert group['kind']=='adamw' and group['weight_decay']==0
        assert torch.isfinite(ctrl.grad).all() and ctrl.grad.abs().sum((1,2,3)).min()>0


def test_bf16_and_multiple_group_tiles(gpu):
    from nanochat.residual_admission import reference_advance
    for dtype in (torch.float32, torch.bfloat16):
        h,u,f = [torch.randn(11,152,device='cuda',dtype=dtype).requires_grad_() for _ in range(3)]
        d = torch.randn(19,2,8,device='cuda').mul(.3).requires_grad_()
        c = torch.randn(19,2,9,device='cuda').mul(.3).requires_grad_()
        got = advance((h,h,u),f,d,c)
        want = reference_advance((h,h,u),f,d,c)
        for a,b in zip(got,want):
            torch.testing.assert_close(a.float(),b.float(),rtol=.008,atol=.002)
        probe = [torch.randn_like(x) for x in got]
        def grad(xs):
            return torch.autograd.grad(sum((x.float()*p.float()).sum() for x,p in zip(xs,probe)),(h,u,f,d,c))
        for a,b in zip(grad(got),grad(want)):
            if dtype==torch.float32:
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
            else:
                assert (a.float()-b.float()).norm() < .025*b.float().norm()+1e-5
