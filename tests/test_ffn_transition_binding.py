import math
from dataclasses import replace

import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.ffn_transition_binding import bind_activations
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def product_posterior_reference(z, mode):
    # Enumerate both permanent bindings; multiply likelihoods of revealed edges directly.
    packets = z.unflatten(-1, (-1, 4, 16))
    strengths = packets.relu().square()
    x = ((packets[..., 0, :] - packets[..., 1, :]).sum(-1)/math.sqrt(32)).tanh()
    y = ((packets[..., 2, :] - packets[..., 3, :]).sum(-1)/math.sqrt(32)).tanh()
    result = []
    for t in range(z.size(1)):
        same = torch.full_like(x[:, t], .75)
        swap = torch.full_like(x[:, t], .25)
        sign = {'history': 1., 'fixed': 0., 'reverse': -1.}[mode]
        for j in range(max(0,t-4),t):
            link = sign * .5 * x[:,j] * y[:,j+1]
            same = same * ((1+link)/2)
            swap = swap * ((1-link)/2)
        p = (same/(same+swap)).unsqueeze(-1)
        a,b,c,d = strengths[:,t].unbind(-2)
        result.append(torch.stack((p*a+(1-p)*b,(1-p)*a+p*b,c,d),-2).flatten(-3))
    return torch.stack(result,1)


def test_posterior_gradients_and_streaming(gpu):
    z = torch.randn(2,11,128,dtype=torch.float64,device='cuda',requires_grad=True)
    upstream = torch.randn_like(z)
    for mode in ('history','fixed','reverse'):
        actual,_ = bind_activations(z,mode)
        ref = product_posterior_reference(z,mode)
        torch.testing.assert_close(actual,ref,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(actual,z,upstream)[0],
                                   torch.autograd.grad(ref,z,upstream)[0],rtol=1e-10,atol=1e-10)
        history = None
        parts = []
        for i,j in ((0,1),(1,3),(3,4),(4,11)):
            part,history = bind_activations(z[:,i:j],mode,history,save_history=True)
            parts.append(part)
        torch.testing.assert_close(torch.cat(parts,1),ref,rtol=1e-12,atol=1e-12)
        act = actual.unflatten(-1,(-1,4,16))
        original = z.relu().square().unflatten(-1,(-1,4,16))
        torch.testing.assert_close(act[...,:2,:].sum(-2),original[...,:2,:].sum(-2))


def test_vanilla_initialization_decoding_and_cache_forks(gpu):
    cfg=ConnectionConfig(depth=4,width=128,heads=2,sequence_length=32,
                         vocab_size=256,streams=1,residual_projection_init='zero')
    vanilla=make(cfg,perturb=False)
    seed_all(42)
    model=make(replace(cfg,ffn_transition_binding=True),perturb=False)
    assert dict(model.named_parameters()).keys()==dict(vanilla.named_parameters()).keys()
    for name,p in vanilla.named_parameters():
        assert torch.equal(p,model.get_parameter(name))
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids,labels=inputs()
    with torch.no_grad():
        assert torch.equal(model(ids),vanilla(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        full=model(ids)
        other=ids.clone()
        other[:,8:]=(other[:,8:]+17)%cfg.vocab_size
        assert torch.equal(full[:,:8],model(other)[:,:8])
        for mode in ('fixed','reverse'):
            for block in model.blocks:
                block.binding_mode=mode
            assert not torch.equal(model(ids),full)
        for block in model.blocks:
            block.binding_mode='history'
        cache=KVCache(2,2,32,64,4,'cuda',torch.bfloat16)
        streamed=torch.cat([model(ids[:,i:j].contiguous(),kv_cache=cache)
                            for i,j in ((0,3),(3,5),(5,16))],dim=1)
        assert cache.get_pos()==16 and (streamed-full).norm()<.025*full.norm()
        single=KVCache(1,2,32,64,4,'cuda',torch.bfloat16)
        model(ids[:1,:7].contiguous(),kv_cache=single)
        cache.reset()
        assert not cache.ffn_binding_history
        cache.prefill(single)
        assert len(cache.ffn_binding_history)==4
        for layer,arr in single.ffn_binding_history.items():
            assert torch.equal(cache.ffn_binding_history[layer][1],arr[0])
            assert cache.ffn_binding_history[layer].data_ptr()!=arr.data_ptr()
        fork_ids=ids.clone()
        fork_ids[1,:7]=ids[0,:7]
        result=model(fork_ids[:,7:].contiguous(),kv_cache=cache)
        ref=model(fork_ids)[:,7:]
        assert (result-ref).norm()<.025*ref.norm()
    loss=model(ids,labels)
    assert torch.isfinite(loss)
    loss.backward()
    for p in (model.blocks[0].mlp.c_fc.weight,model.blocks[-1].mlp.c_proj.weight,model.wte.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
