from dataclasses import replace

import torch
from torch.nn import functional as F

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, future_prediction_sum, optimizer_for
from nanochat.packed_training import evaluate, train_step


def test_shift_mask_and_stop_gradient():
    torch.manual_seed(42)
    pred = torch.randn(2, 5, 8, device='cuda', requires_grad=True)
    state = torch.randn_like(pred, requires_grad=True)
    ids = torch.tensor([[0, 4, 0, 5, 6], [0, 0, 2, 3, 0]], device='cuda')
    mask = ids[:, 1:] != 0
    value = future_prediction_sum(pred, state, mask)
    positions = [(0, 0), (0, 2), (0, 3), (1, 1), (1, 2)]
    reference = sum((F.rms_norm(pred[b,t], (8,), eps=1e-6) -
                     F.rms_norm(state[b,t+1].detach(), (8,), eps=1e-6)).square().mean() for b,t in positions)
    torch.testing.assert_close(value, reference)
    value.backward()
    assert state.grad is None
    expected = torch.cat([mask, torch.zeros_like(mask[:, :1])], dim=1)
    assert torch.equal(pred.grad.abs().sum(-1) > 0, expected)
    assert future_prediction_sum(pred[:, :1], state[:, :1], mask[:, :0]).item() == 0


def test_predictor_fusion_is_causal_and_receives_ntp_gradients():
    configure_attention('fa2')
    config = ConnectionConfig(depth=2, width=64, heads=1, vocab_size=256, sequence_length=16,
                              residual_projection_init='normal')
    torch.manual_seed(42)
    baseline = ConnectionModel(config).prepare()
    torch.manual_seed(42)
    model = ConnectionModel(replace(config, future_latent_prediction=True)).prepare()
    weights = dict(model.named_parameters())
    for name, param in baseline.named_parameters():
        assert torch.equal(param, weights[name])
    ids = torch.randint(1, 256, (2, 16), device='cuda')
    targets = torch.roll(ids, -1, dims=1)
    altered = ids.clone()
    altered[:, 8:] = (altered[:, 8:] + 17) % 256
    with torch.no_grad():
        logits = model(ids)
        assert torch.equal(logits[:, :8], model(altered)[:, :8])
        assert not torch.equal(logits[:, -1], baseline(ids)[:, -1])
    observed = []
    hooks = [b.future_predictor.register_forward_hook(lambda mod, inp, out: observed.append((inp[0],out)))
             for b in model.blocks]
    valid = torch.ones_like(ids[:, 1:], dtype=torch.bool)
    ntp, aux = model.future_latent_losses(ids, targets, valid)
    for hook in hooks:
        hook.remove()
    assert len(observed) == config.depth
    torch.testing.assert_close(aux, sum(future_prediction_sum(p,h,valid) for h,p in observed)/config.depth)
    ntp.backward()
    for b in model.blocks:
        assert all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in b.future_predictor.parameters())
    opt,_ = optimizer_for(model)
    muon = {id(p) for g in opt.param_groups if g['kind']=='muon' for p in g['params']}
    assert all(id(p) in muon for b in model.blocks for p in b.future_predictor.parameters())


def test_optimizer_batch_normalization_and_clean_validation():
    class Packed:
        bos_token_id = 0
        arrays = {'dev': range(4)}
        def batch(self, split, start, n):
            return rows[start:start+n, :-1].contiguous(), rows[start:start+n, 1:].contiguous()

    configure_attention('fa2')
    config = ConnectionConfig(depth=2, width=64, heads=1, vocab_size=256, sequence_length=16,
                              future_latent_prediction=True)
    model = ConnectionModel(config).prepare()
    rows = torch.randint(1, 256, (4,17), device='cuda')
    rows[:, 0] = 0
    rows[:2, 1:16] = 0  # First microbatch has no valid auxiliary targets.
    data = Packed()
    ids, targets = data.batch('dev', 0, 4)
    with torch.no_grad():
        mask = ids[:,1:] != 0
        ce, loss_sum = model.future_latent_losses(ids, targets, mask)
        mse = (loss_sum / mask.sum()).item()
        clean = model(ids,targets).item()
    metrics = {}
    val, _ = evaluate(model, data, microbatch=2, prediction_metrics=metrics)
    assert abs(val-clean)<1e-4 and abs(metrics['prediction_mse']-mse)<1e-4
    stats = {}
    # LR zero keeps the readout fixed while exercising the production accumulation path.
    loss = train_step(model, torch.optim.SGD(model.parameters(),lr=0.), data, 0, microbatch=2,
                      batch_tokens=64, prediction_weight=.1, prediction_metrics=stats)
    assert abs(stats['ntp_ce']-ce.item())<1e-4
    assert abs(stats['prediction_mse']-mse)<1e-4
    assert abs(loss-(val+.1*mse))<1e-4
