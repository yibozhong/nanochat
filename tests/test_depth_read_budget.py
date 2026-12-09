from dataclasses import replace
import math

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.depth_read_budget import allocate
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_streaming_reads_match_individual_source_accounts_and_gradients(gpu):
    # Each account in the independent reference is associated with a single write.
    depth, groups, channels = 5, 2, 4
    def sample(*shape):
        return torch.randn(shape, dtype=torch.float64, device='cuda', requires_grad=True)
    lexical = sample(2, 3, groups, channels)
    writes = sample(depth, 2, 2, 3, groups, channels)
    queries = sample(depth-1, 2, groups, channels+1)
    base = lexical.flatten(-2)
    banks = tuple(write.flatten(-2) for write in writes[0])
    base = base + banks[0] + banks[1]
    accounts = [torch.full_like(writes[0, ..., :1], depth)]
    payments = [[] for _ in range(depth)]
    actual, reference = [], []
    for i in range(1, depth):
        later = depth-i
        read, carry, a, f = allocate(base, *banks, queries[i-1], later, 'spend')
        # Reconstruct the default read independently from the unspent original writes.
        avg = sum(accounts[j]*writes[j] for j in range(i)) / (later+1)
        current = lexical + avg.sum(0)
        receiver = current / (current.square().mean(-1, keepdim=True) + .05**2).sqrt()
        key = avg / (avg.square().mean(-1, keepdim=True) + .05**2).sqrt()
        q = queries[i-1, :, None, None]
        raw = (key * (q[..., :-1] + q[..., -1:]*receiver)).sum(-1, keepdim=True)/math.sqrt(channels)
        fraction = torch.sigmoid(2*torch.tanh(raw/2) - math.log(later))
        taken = [acc*fraction for acc in accounts]
        for j, value in enumerate(taken):
            payments[j].append(value)
        expected = lexical + sum(value*writes[j] for j, value in enumerate(taken)).sum(0)
        actual.append(read)
        reference.append(expected.flatten(-2))
        accounts = [acc-value for acc, value in zip(accounts,taken)]
        accounts.append(torch.full_like(accounts[0], later))
        banks = a + writes[i,0].flatten(-2), f + writes[i,1].flatten(-2)
        base = carry + writes[i,0].flatten(-2) + writes[i,1].flatten(-2)
    actual.append(base)
    reference.append((lexical + sum(acc*writes[j] for j, acc in enumerate(accounts)).sum(0)).flatten(-2))
    for j, acc in enumerate(accounts):
        total = sum(payments[j], acc)
        torch.testing.assert_close(total, torch.full_like(total, depth-j))
        assert all((v>0).all() for v in [acc, *payments[j]])
    actual, reference = torch.stack(actual), torch.stack(reference)
    torch.testing.assert_close(actual, reference)
    probe = torch.randn_like(reference)
    for a, b in zip(torch.autograd.grad((actual*probe).sum(), (queries,writes,lexical)),
                    torch.autograd.grad((reference*probe).sum(), (queries,writes,lexical))):
        torch.testing.assert_close(a, b)


def test_paired_model_neutrality_routing_and_causal_cache(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32,
                           vocab_size=256, streams=1, residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(cfg, depth_read_budget=True, vanilla_value_embeddings=True)
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, depth_read_budget=True), perturb=False)
    for name, value in vanilla.named_parameters():
        assert torch.equal(value, model.get_parameter(name))
    optimizer, _ = optimizer_for(model)
    groups = [g for g in optimizer.param_groups if any(model.budget_queries is p for p in g['params'])]
    assert len(groups) == 1 and groups[0]['kind'] == 'adamw' and groups[0]['weight_decay'] == 0
    ids, labels = inputs()
    with torch.no_grad():
        for block in vanilla.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        missing, unexpected = model.load_state_dict(vanilla.state_dict(), strict=False)
        assert missing == ['budget_queries'] and not unexpected
        assert torch.equal(vanilla(ids), model(ids))
        model.budget_queries.normal_(std=.35)
        full = model(ids)
        alt = ids.clone()
        alt[:,8:] = (alt[:,8:]+17) % cfg.vocab_size
        assert torch.equal(full[:,:8], model(alt)[:,:8])
        cache = KVCache(2, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        chunks = [model(ids[:,i:j].contiguous(), kv_cache=cache) for i,j in ((0,3),(3,5),(5,16))]
        assert cache.get_pos() == 16 and (torch.cat(chunks,dim=1)-full).norm() < .025*full.norm()
        for mode in ('renew', 'plain', 'reverse'):
            for block in model.blocks:
                block.budget_mode = mode
            prediction = model(ids)
            assert not torch.equal(full, prediction)
            if mode == 'plain':
                assert torch.equal(prediction, vanilla(ids))
        for block in model.blocks:
            block.budget_mode = 'spend'
    loss = model(ids, labels)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert (model.budget_queries.grad.flatten(1).norm(dim=1)>0).all()
