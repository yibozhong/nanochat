"""Mixed-Hessian reference and single-GPU checks on the actual FA2/CCE training path."""
import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nanochat.connection_experiment import configure_attention, match_vanilla_initialization
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for, schedule
from nanochat.historical_data import HistoricalDataOptimization, PROBE_RADIUS
from nanochat.packed_training import PackedData, seed_all, train_step


class SmoothNTP(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(11, 8)
        self.layer = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 11, bias=False)

    def forward(self, ids, targets, input_embeddings=None):
        x = self.wte(ids) if input_embeddings is None else input_embeddings
        h = self.layer(x.cumsum(dim=1)).tanh()
        return F.cross_entropy(self.head(h).flatten(0, 1), targets.flatten())


@pytest.mark.parametrize('direction', ['full', 'embedding_only', 'zero'])
def test_central_difference_matches_exact_mixed_hvp(direction):
    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SmoothNTP().cuda()
    hist = HistoricalDataOptimization(.1)
    ids = torch.tensor([[0, 0, 1, 3], [2, 3, 2, 4]], device='cuda')
    targets = ids.roll(-1, 1)
    model(targets, ids).backward()
    for name, p in model.named_parameters():
        if direction == 'zero' or (direction == 'embedding_only' and name != 'wte.weight'):
            p.grad.zero_()
    hist.capture(model)
    model.zero_grad(set_to_none=True)
    embeddings = model.wte(ids)
    delta = torch.zeros_like(embeddings, requires_grad=True)
    param_grad = torch.autograd.grad(model(ids, targets, embeddings + delta), tuple(model.parameters()), create_graph=True)
    objective = sum((g * hist.previous[name]).sum() for (name, _), g in zip(model.named_parameters(), param_grad))
    q, = torch.autograd.grad(objective, delta)
    dims = (-2, -1)
    reference = .1 * q * (embeddings.norm(dim=dims, keepdim=True) / q.norm(dim=dims, keepdim=True).clamp_min(1e-20))
    actual = hist.perturbation(model, ids, targets, embeddings, hist.probes(model, radius=.003))
    torch.testing.assert_close(actual, reference, rtol=.002, atol=3e-4)
    assert not actual.requires_grad and all(p.grad is None for p in model.parameters())


def test_packed_bf16_ascent_and_clean_first_step():
    if not Path('../data/manifest.json').exists():
        pytest.skip('Requires the transferred packed cache on the allocated GPU')
    strength = json.loads(Path('source.json').read_text())['historical_strength']
    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    configure_attention('fa2')
    config = ConnectionConfig(streams=1, window_pattern='L', residual_projection_init='zero')
    model = ConnectionModel(config).prepare(compile_blocks=True)
    match_vanilla_initialization(model, 42)
    opt, wd = optimizer_for(model)
    hist = HistoricalDataOptimization(strength)
    assert hist.probes(model) is None
    data = PackedData('../data')
    # Accumulate over two microbatches and independently retain the raw gradient.
    saved = {}
    def remember(opt, args, kwargs):
        saved.update({n: p.grad.clone() for n, p in model.named_parameters()})
    schedule(opt, 0, 30518, wd)
    with opt.register_step_pre_hook(remember):
        train_step(model, opt, data, 0, microbatch=8, historical=hist)
    assert all(torch.equal(g, hist.previous[n]) for n, g in saved.items())
    opt.zero_grad(set_to_none=True)
    saved_ids = {n: (id(p), p._version) for n, p in model.named_parameters()}
    x, y = data.batch('train', 16, 16)
    original_ids, original_targets = x.clone(), y.clone()
    original_table = model.wte.weight.detach().clone()
    embeddings = model.wte(x)
    restored = HistoricalDataOptimization(strength)
    restored.restore(model, {k: v.cpu() for k, v in saved.items()}, step=1)
    assert all(torch.equal(g, restored.previous[n]) for n, g in hist.previous.items())

    delta = restored.perturbation(model, x, y, embeddings, restored.probes(model))
    half = hist.perturbation(model, x, y, embeddings, hist.probes(model, radius=PROBE_RADIUS/2))
    cosine = F.cosine_similarity(delta.flatten(1), half.flatten(1), dim=1)
    assert torch.equal(model.wte.weight, original_table) and torch.equal(x, original_ids) and torch.equal(y, original_targets)
    assert saved_ids == {n: (id(p), p._version) for n, p in model.named_parameters()}
    assert not delta.requires_grad and all(p.grad is None for p in model.parameters())
    dims = (-2, -1)
    clean = embeddings.detach().float()
    applied = (clean + delta).to(embeddings.dtype).float() - clean
    ratio = applied.norm(dim=dims) / clean.norm(dim=dims)
    torch.testing.assert_close(delta.norm(dim=dims)/clean.norm(dim=dims), torch.full_like(ratio, strength))
    assert torch.isfinite(ratio).all() and torch.isfinite(cosine).all()

    def alignment(offset):
        inputs = (model.wte(x) + offset).to(embeddings.dtype)
        gradients = torch.autograd.grad(model(x, y, input_embeddings=inputs), tuple(model.parameters()))
        return torch.stack([(g.float() * hist.previous[n].float()).sum()
                            for (n, _), g in zip(model.named_parameters(), gradients)]).sum().item()

    initial, perturbed = alignment(0.), alignment(delta)
    result = dict(relative_norm_min=ratio.min().item(), relative_norm_max=ratio.max().item(),
                  half_radius_cosine=cosine.mean().item(), clean_alignment=initial, perturbed_alignment=perturbed)
    print('HISTORICAL_ASCENT', json.dumps(result), flush=True)
    assert result['half_radius_cosine'] > .8 and perturbed > initial, result
    if path := os.getenv('HISTORICAL_GATE_JSON'):
        Path(path).write_text(json.dumps(result, indent=2) + '\n')
