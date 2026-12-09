from dataclasses import replace

import torch

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig
from nanochat.packed_training import seed_all
from nanochat.readout_inverse_feedback import inverse_feedback, readout_input
from test_momentum import gpu, inputs, make


def test_feedback_solves_ridge_problem_and_preserves_gradient_size(gpu):
    dtype = torch.float64
    w = torch.randn(19, 6, device='cuda', dtype=dtype)
    w[:, -1] = w[:, 0]  # Singular readout.
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    r = torch.randn(7, 19, device='cuda', dtype=dtype)
    r[0] = 0
    ordinary = r @ w
    ridge = s.square().mean() / 8
    solution = ((r @ u) * (s / (s.square() + ridge))) @ vh
    expected = torch.nn.functional.normalize(solution, dim=-1) * ordinary.norm(dim=-1, keepdim=True)
    actual = inverse_feedback(ordinary, w)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.norm(dim=-1), ordinary.norm(dim=-1))
    assert (actual[1:] * ordinary[1:]).sum(-1).min() > 0
    torch.testing.assert_close(inverse_feedback(ordinary, torch.zeros_like(w)), ordinary)
    torch.testing.assert_close(inverse_feedback(ordinary, 2*w), actual)


def test_feedback_affects_only_gradients_from_the_head(gpu):
    x = torch.randn(3, 6, device='cuda', dtype=torch.float64, requires_grad=True)
    w = torch.randn(16, 6, device='cuda', dtype=x.dtype, requires_grad=True)
    r = torch.randn(3, 16, device=x.device, dtype=x.dtype)
    other = torch.randn_like(x)
    loss = ((readout_input(x, w) @ w.T) * r).sum() + (x * other).sum()
    loss.backward()
    torch.testing.assert_close(w.grad, r.T @ x.detach())
    torch.testing.assert_close(x.grad, inverse_feedback(r @ w.detach(), w.detach()) + other)


def test_packed_model_preserves_likelihood_and_head_updates(gpu):
    cfg = ConnectionConfig(depth=2, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    vanilla = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, readout_inverse_feedback=True), perturb=False)
    ids, labels = inputs()
    assert all(torch.equal(p, vanilla.get_parameter(n)) for n, p in model.named_parameters())
    assert set(dict(model.named_parameters())) == set(dict(vanilla.named_parameters()))
    assert not model.value_embeds
    with torch.no_grad():
        assert torch.equal(model(ids), vanilla(ids))
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 11) % cfg.vocab_size
        assert torch.equal(model(ids)[:, :8], model(changed)[:, :8])
    for dense in (True, False):
        for m in (model, vanilla):
            m.zero_grad(set_to_none=True)
        losses = [m(ids, labels, dense=dense) for m in (model, vanilla)]
        torch.testing.assert_close(*losses)
        for loss in losses:
            loss.backward()
        torch.testing.assert_close(model.lm_head.weight.grad, vanilla.lm_head.weight.grad, atol=1e-5, rtol=.015)
        assert (model.wte.weight.grad.float() - vanilla.wte.weight.grad.float()).norm() > 0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    cost = model_cost(model.config)
    split_cost = model_cost(model.config, batch=2, microbatch=1)
    assert cost['estimated_forward_flops'] == model_cost(cfg)['estimated_forward_flops']
    assert cost['estimated_training_flops'] == model_cost(cfg)['estimated_training_flops'] + cost['readout_inverse_feedback_backward_flops']
    assert split_cost['readout_inverse_feedback_backward_flops'] == 2*cost['readout_inverse_feedback_backward_flops']
