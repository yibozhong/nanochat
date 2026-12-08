"""Exact prefix oracle, full-vocabulary CE and incremental decoding on GPU."""
from dataclasses import replace
import math

import torch
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.connection_cost import model_cost
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from nanochat.suffix_evidence import COPY_FRACTION, suffix_evidence
from test_momentum import gpu, make


def oracle(ids, observed):
    """Rebuild each answer from the visible prefix only; no vectorized indexing."""
    out = []
    for t in range(len(ids)):
        answer = (0, 0, 0.)
        for k in range(1, min(3, t+1) + 1):
            past = [s for s in range(k-1, t) if ids[s-k+1:s+1] == ids[t-k+1:t+1]]
            if not past:
                continue
            evidence = 0.
            for j in range(max(1, len(past)-3), len(past)):
                s = past[j]
                hit = ids[s+1] == ids[past[j-1]+1]
                evidence += math.log(1-COPY_FRACTION + (COPY_FRACTION * math.exp(-observed[s]) if hit else 0.))
            answer = ids[past[-1]+1], k, evidence
        out.append(answer)
    return out


def sequence():
    return torch.tensor([[1,2,3,1,2,3,1,2,9,1,2,3,1,2,3,1],
                         [2,2,2,3,2,2,2,4,2,2,2,3,2,2,2,2]], device='cuda')


def test_suffix_indices_and_evidence(gpu):
    ids = sequence()
    obs = -torch.rand(ids.shape, device='cuda')*7
    candidate, order, scores = suffix_evidence(ids, obs, 256)
    reference = [oracle(row, values) for row, values in zip(ids.tolist(), obs.tolist())]
    for i, tensor in enumerate((candidate, order, scores)):
        target = torch.tensor([[entry[i] for entry in row] for row in reference], device='cuda', dtype=tensor.dtype)
        torch.testing.assert_close(tensor, target)
    for cut in (1, 4, 12):
        parts = suffix_evidence(ids[:, :cut], obs[:, :cut], 256)
        for actual, full in zip(parts, (candidate, order, scores)):
            torch.testing.assert_close(actual, full[:, :cut])


def test_mixture_ce_gradients_and_cache(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256, streams=1)
    plain = make(cfg)
    seed_all(42)
    model = make(replace(cfg, suffix_expert_evidence=True))
    ids = sequence()
    targets = torch.cat([ids[:, 1:], ids[:, :1]], 1)
    with torch.no_grad():
        for name, ref in plain.named_parameters():
            assert torch.equal(model.get_parameter(name), ref)
        assert torch.equal(model.readout(model.hidden(ids)), plain(ids))
        head = model.suffix_head
        assert sum(p.numel() for p in head.parameters()) == model_cost(model.config)['additional_parameters']
        logits = model(ids)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(logits[..., 0]))
        changed = ids.clone()
        changed[:, 9:] = (changed[:, 9:] + 7) % cfg.vocab_size
        torch.testing.assert_close(logits[:, :9], model(changed)[:, :9])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        prefix = model(ids[:, :8].contiguous(), kv_cache=cache)
        restored = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        restored.prefill(cache)
        suffix = model(ids[:, 8:].contiguous(), kv_cache=restored)
        torch.testing.assert_close(torch.cat([prefix, suffix], 1), logits, atol=.04, rtol=.01)
        restored.reset()
        assert restored.suffix_history is None
        labels = targets.clone()
        labels[:, 1:5] = -100
        labels[:, 7] = 41
        dense = model(ids, labels, dense=True, loss_reduction='none')
        fast = model(ids, labels, loss_reduction='none')
        torch.testing.assert_close(fast, dense, atol=.012, rtol=.003)
        original = model(ids, targets, loss_reduction='none')
        torch.testing.assert_close(fast[labels==targets], original[labels==targets], atol=.001, rtol=.001)
    weights = (head.prior_logits, head.context_weight, model.lm_head.weight, model.wte.weight)
    ref = torch.autograd.grad(model(ids, targets, dense=True), weights)
    actual = torch.autograd.grad(model(ids, targets), weights)
    for g, r in zip(actual, ref):
        assert torch.isfinite(g).all() and g.norm()>0
        assert (g.float()-r.float()).norm() < .04*r.float().norm() + 1e-6
    opt, _ = optimizer_for(model)
    assert any(all(any(p is w for p in group['params']) for w in head.parameters())
               and group['kind']=='adamw' and group['weight_decay']==0 for group in opt.param_groups)
