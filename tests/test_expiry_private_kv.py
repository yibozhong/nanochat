import torch

from nanochat.expiry_visibility import attention_inputs
from nanochat.gpt import norm
from nanochat.writer_expiry import horizon_read
from expiry_model_checks import model_checks
from test_momentum import gpu


def test_temporary_write_cannot_modify_public_input(gpu):
    permanent, temporary = (torch.randn(3, 32, device='cuda', requires_grad=True) for _ in range(2))
    zero = torch.zeros_like(permanent)
    state = permanent + temporary, temporary, zero, zero, zero
    gains = torch.randn(2, 32, device='cuda')
    local = horizon_read(state, gains)
    query, public = attention_inputs(state, local)
    torch.testing.assert_close(public, norm(permanent), atol=4e-6, rtol=1e-5)
    torch.testing.assert_close(query, norm(permanent + (1+2*gains[0].tanh())*temporary))
    cotangent = torch.randn_like(public)
    dpub, = torch.autograd.grad((public*cotangent).sum(), temporary, retain_graph=True)
    dquery, = torch.autograd.grad((query*cotangent).sum(), temporary)
    assert dpub.count_nonzero() == 0 and dquery.norm() > 0


def test_projected_keys_values_exclude_an_unpublished_write(gpu):
    from nanochat.connection_model import ConnectionConfig
    from test_momentum import make
    cfg = ConnectionConfig(depth=2,width=128,heads=2,sequence_length=32,vocab_size=256,streams=1,
                           writer_expiry=True,expiry_horizon_read=True,expiry_private_kv=True)
    model = make(cfg)
    block = model.blocks[1]
    a = torch.zeros(2,8,128,device='cuda',dtype=torch.bfloat16)
    temp = torch.ones_like(a)
    base = torch.randn_like(a).round()
    observed = {}
    hooks = [p.register_forward_pre_hook(lambda m, inp, name=name: observed.setdefault(name, []).append(inp[0].detach().clone()))
             for name,p in [('q',block.attn.c_q),('k',block.attn.c_k),('v',block.attn.c_v)]]
    try:
        for msg in (a,temp):
            block((base+msg,msg,a,a,a),model.cos[:,:8],model.sin[:,:8],
                  expiry_controls=model.expiry_controls[2:4], horizon_gains=(model.horizon_gains[1],model.horizon_gains[2]))
    finally:
        for hook in hooks:
            hook.remove()
    assert torch.equal(*observed['k']) and torch.equal(*observed['v']) and not torch.equal(*observed['q'])


def test_fresh_cache_and_backward(gpu):
    model_checks('expiry_private_kv')
