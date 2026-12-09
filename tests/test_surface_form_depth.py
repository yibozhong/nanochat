from dataclasses import replace

import torch
from torch.nn import functional as F

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.surface_forms import SurfaceForms
from test_momentum import gpu, inputs, make


def test_group_mass_and_two_depth_loss_gradients(gpu):
    groups = [[0, 2, 5], [1, 3]]
    readout = SurfaceForms(6, groups).cuda()
    top, mid = [torch.randn(2, 4, 16, device='cuda', requires_grad=True) for _ in range(2)]
    weight = torch.randn(6, 16, device='cuda', requires_grad=True)
    targets = torch.tensor([[0, 1, 2, 3], [4, 5, 1, -100]], device='cuda')
    cap = lambda x: 15*(x/15).tanh()
    t, m = cap(top @ weight.T), cap(mid @ weight.T)
    logp = t.log_softmax(-1)
    expected = torch.empty_like(t)
    for indices in [*groups, [4]]:
        expected[..., indices] = logp[..., indices].logsumexp(-1, keepdim=True) + m[..., indices].log_softmax(-1)
    dense = readout.adjust_logits(t, mid, weight)
    torch.testing.assert_close(dense.log_softmax(-1), expected, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(dense.logsumexp(-1), t.logsumexp(-1))
    torch.testing.assert_close(dense[..., 4], t[..., 4])
    for g in groups:
        torch.testing.assert_close(dense.softmax(-1)[...,g].sum(-1), t.softmax(-1)[...,g].sum(-1))
    oracle = F.nll_loss(expected.flatten(0,1), targets.flatten(), reduction='none').view_as(targets)
    for mode in ('none', 'sum', 'mean'):
        a,b = readout.conditional_ce(top, mid, weight, targets, mode)
        base = F.cross_entropy(t.flatten(0,1), targets.flatten(), reduction=mode)
        if mode=='none':
            base = base.view_as(targets)
            assert a[1, 0] == b[1, 0] == 0
            desired = oracle
        else:
            desired = oracle.sum() if mode=='sum' else oracle.sum() / (targets != -100).sum()
        loss = base + (b-a)
        torch.testing.assert_close(loss, desired, atol=4e-6, rtol=2e-5)
    actual_grads = torch.autograd.grad(loss, (top,mid,weight), retain_graph=True)
    ref_grads = torch.autograd.grad(desired, (top,mid,weight))
    for actual, ref in zip(actual_grads, ref_grads):
        torch.testing.assert_close(actual, ref, atol=4e-6, rtol=2e-5)


def test_equal_depths_and_independent_singletons(gpu):
    forms = SurfaceForms(7, [[1,3,4],[2,6]]).cuda()
    h = torch.randn(3, 4, 16, device='cuda', requires_grad=True)
    w = torch.randn(7, 16, device='cuda', requires_grad=True)
    targets = torch.randint(0, 7, (3, 4), device='cuda')
    a,b = forms.conditional_ce(h, h, w, targets, 'none')
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    t = 15*(F.linear(h,w)/15).tanh()
    torch.testing.assert_close(forms.adjust_logits(t, h, w), t)
    torch.testing.assert_close(SurfaceForms(7, []).cuda().adjust_logits(t,h,w), t)
    toks = forms.member_ids.tolist()
    assert set(toks) == {1,2,3,4,6} and len(toks) == len(set(toks))
    assert not list(forms.parameters())


def test_packed_causal_readout_and_exact_components(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=32768,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, surface_form_depth=True), perturb=False)
    assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters()))
    assert all(torch.equal(p, vanilla.get_parameter(n)) for n,p in model.named_parameters())
    assert model.surface_forms.count == 4898 and model.surface_forms.member_ids.numel() == 12895
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    ids, _ = inputs()
    # Include real multi-member classes in both dense and fused gradient checks.
    labels = model.surface_forms.member_ids[:ids.numel()].view_as(ids)
    with torch.no_grad():
        torch.testing.assert_close(model(ids,labels), vanilla(ids,labels), atol=1e-6, rtol=0)
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.025)
            b.mlp.c_proj.weight.normal_(std=.025)
        logits = model(ids)
        changed=ids.clone()
        changed[:,8:] = (changed[:,8:]+9) % cfg.vocab_size
        assert torch.equal(logits[:,:8], model(changed)[:,:8])
        cache=KVCache(2, cfg.heads, 32, 64, cfg.depth, 'cuda',torch.bfloat16)
        parts=[model(ids[:,a:b].contiguous(),kv_cache=cache) for a,b in ((0,4),(4,5),(5,16))]
        assert (torch.cat(parts,1)-logits).norm() < .03*logits.norm()
    metrics = {}
    fused=model(ids, labels, form_metrics=metrics)
    dense=model(ids, labels, dense=True)
    torch.testing.assert_close(fused, dense, atol=.002, rtol=0)
    torch.testing.assert_close(fused.detach(), metrics['class_ce']+metrics['form_ce'], atol=2e-6, rtol=0)
    with torch.no_grad():
        top, _ = model.hidden(ids).chunk(2, dim=-1)
        scores = 15*(F.linear(top, model.lm_head.weight.to(top.dtype)).float()/15).tanh()
        top_only = F.cross_entropy(scores.flatten(0, 1), labels.flatten())
        torch.testing.assert_close(metrics['top_only_ce'], top_only, atol=.002, rtol=0)
        assert metrics['top_only_ce'] >= metrics['class_ce']-2e-6
    gf=torch.autograd.grad(fused, (model.wte.weight, model.lm_head.weight))
    gd=torch.autograd.grad(dense, (model.wte.weight, model.lm_head.weight))
    for a,b in zip(gf,gd):
        assert torch.isfinite(a).all() and (a.float()-b.float()).norm() < .035*b.float().norm()
    loss=model(ids,labels)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    cost=model_cost(model.config)
    assert cost['estimated_training_flops'] > model_cost(cfg)['estimated_training_flops']
