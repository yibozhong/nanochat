from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for
from nanochat.packed_training import evaluate, future_prediction_mask, train_step
from nanochat.gpt import norm


@pytest.mark.parametrize('horizon', [1, 2, 3, 5, 6])
def test_document_boundaries_and_row_ends(horizon):
    rows = [[0, 4, 0, 5, 6], [0, 0, 2, 3, 0]]
    ids = torch.tensor(rows, device='cuda')
    expected = [[0 not in row[t+1:t+horizon+1] for t in range(len(row)-horizon)] for row in rows]
    assert future_prediction_mask(ids, 0, horizon).tolist() == expected


@pytest.mark.parametrize('horizon', [1, 2, 17])
def test_predictor_fusion_is_causal_and_receives_ntp_gradients(horizon):
    configure_attention('fa2')
    config = ConnectionConfig(depth=2, width=64, heads=1, vocab_size=256, sequence_length=16,
                              residual_projection_init='normal')
    torch.manual_seed(42)
    baseline = ConnectionModel(config).prepare()
    torch.manual_seed(42)
    model = ConnectionModel(replace(config, future_latent_prediction=True, future_latent_horizon=horizon)).prepare()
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
    predictions = []
    hooks = [b.future_predictor.register_forward_hook(lambda mod, inp, out: predictions.append(out))
             for b in model.blocks]
    ids[:, 5] = 0
    valid = future_prediction_mask(ids, 0, horizon)
    final, aux = model.backbone(norm(model.wte(ids)), token_ids=ids, prediction_mask=valid)
    for hook in hooks:
        hook.remove()
    assert len(predictions) == config.depth
    assert torch.autograd.grad(aux, final, allow_unused=True, retain_graph=True)[0] is None
    # Independent scalar oracle uses one target from the last block for every predictor.
    reference = aux.new_zeros(())
    for b, t in valid.nonzero().tolist():
        target = F.rms_norm(final[b, t+horizon].detach().float(), (config.width,), eps=1e-6)
        for prediction in predictions:
            pred = F.rms_norm(prediction[b, t].float(), (config.width,), eps=1e-6)
            reference = reference + (pred-target).square().mean() / config.depth
    torch.testing.assert_close(aux, reference)
    # The last prediction has no indirect path through deeper predictors.
    grad, = torch.autograd.grad(aux, predictions[-1], retain_graph=True)
    supervised = torch.zeros_like(ids, dtype=torch.bool)
    supervised[:, :valid.size(1)] = valid
    assert torch.equal(grad.abs().sum(-1) > 0, supervised)
    ntp = model.readout(norm(final), targets)
    torch.testing.assert_close(ntp, model(ids, targets))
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
                              future_latent_prediction=True, future_latent_horizon=2)
    model = ConnectionModel(config).prepare()
    rows = torch.randint(1, 256, (4,17), device='cuda')
    rows[:, 0] = 0
    rows[:2, 1:16] = 0  # First microbatch has no valid auxiliary targets.
    data = Packed()
    ids, targets = data.batch('dev', 0, 4)
    with torch.no_grad():
        mask = (ids[:, 1:-1] != 0) & (ids[:, 2:] != 0)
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
