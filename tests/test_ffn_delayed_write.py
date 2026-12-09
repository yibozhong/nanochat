from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.delayed_write import distribute_write
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_matches_emitter_reference_and_gradients(gpu):
    write = torch.randn(2, 7, 8, device='cuda', dtype=torch.float64, requires_grad=True)
    source = torch.randn_like(write, requires_grad=True)
    control = torch.randn(4, 3, device='cuda', dtype=torch.float64, requires_grad=True)
    # Explicitly deliver each source's writes, including those beyond the row
    # for verifying conservation. The model sees only the original row length.
    slots = [torch.zeros_like(write[:, 0]) for _ in range(11)]
    for i in range(7):
        signal = source[:, i].reshape(2, 4, 2)
        gate = (signal * control[:, :2]).sum(-1).add(control[:, 2]).sigmoid()
        sent = write[:, i] * gate.repeat_interleave(2, dim=-1)
        slots[i] = slots[i] + write[:, i] - sent
        left, right = sent.chunk(2, dim=-1)
        slots[i+1] = slots[i+1] + torch.cat((left, torch.zeros_like(right)), dim=-1)
        slots[i+4] = slots[i+4] + torch.cat((torch.zeros_like(left), right), dim=-1)
    full = torch.stack(slots, dim=1)
    torch.testing.assert_close(write.sum(1), full.sum(1))
    got = distribute_write(write, source, control)
    torch.testing.assert_close(got, full[:, :7])
    errors = torch.randn_like(got)
    params = write, source, control
    for measured, expected in zip(torch.autograd.grad(got, params, errors),
                                  torch.autograd.grad(full[:, :7], params, errors)):
        torch.testing.assert_close(measured, expected)
    pending = {}
    chunks = [distribute_write(write[:, i:j], source[:, i:j], control, pending=pending)
              for i, j in ((0, 1), (1, 3), (3, 7))]
    torch.testing.assert_close(torch.cat(chunks, dim=1), got)
    for (layer, delay), tail in pending.items():
        assert layer == 0 and tail.shape == (2, delay, 4)


def test_backbone_cache_fork_and_routing(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32,
                           vocab_size=256, streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, ffn_delayed_write=True), perturb=False)
    extra = cfg.depth * (cfg.width + 2 * cfg.heads)
    assert model_cost(model.config)['additional_parameters'] == extra == model.delay_controls.numel()
    assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters())) | {'delay_controls'}
    for name, p in vanilla.named_parameters():
        assert torch.equal(p, model.get_parameter(name))
    opt, _ = optimizer_for(model)
    group, = [g for g in opt.param_groups if any(p is model.delay_controls for p in g['params'])]
    assert group['kind'] == 'adamw' and group['weight_decay'] == 0
    ids, targets = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids), vanilla(ids))
        for b in model.blocks:
            b.attn.c_proj.weight.normal_(std=.02)
            b.mlp.c_proj.weight.normal_(std=.02)
        model.delay_controls[:, :, :-1].normal_(std=.1)
        vanilla.load_state_dict({k: model.get_parameter(k) for k, _ in vanilla.named_parameters()})
        for b in model.blocks:
            b.delay_mode = 'immediate'
        assert torch.equal(model(ids), vanilla(ids))
        for b in model.blocks:
            b.delay_mode = 'fixed'
        fixed = model(ids)
        for b in model.blocks:
            b.delay_mode = 'source'
        full = model(ids)
        assert not torch.equal(fixed, full)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 17) % cfg.vocab_size
        assert torch.equal(full[:, :8], model(changed)[:, :8])
        one = KVCache(1, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        fork = KVCache(2, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        model(ids[:1, :3].contiguous(), kv_cache=one)
        fork.prefill(one)
        assert len(fork.ffn_pending) == 2*cfg.depth
        for key, tail in one.ffn_pending.items():
            assert torch.equal(fork.ffn_pending[key], tail.expand(2, -1, -1))
        branches = torch.cat((ids[:1, :3].expand(2, -1), ids[:, 3:]), dim=1)
        expected = model(branches)[:, 3:]
        got = torch.cat([model(ids[:, i:j].contiguous(), kv_cache=fork)
                         for i, j in ((3, 4), (4, 6), (6, 16))], dim=1)
        assert fork.get_pos() == 16 and (got-expected).norm() < .025*expected.norm()
        fork.reset()
        assert fork.get_pos() == 0 and not fork.ffn_pending
    loss = model(ids, targets)
    assert torch.isfinite(loss)
    loss.backward()
    for param in (model.delay_controls, model.blocks[0].mlp.c_proj.weight, model.blocks[-1].attn.c_q.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
