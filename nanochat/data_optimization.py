"""Perturb packed NTP embeddings to align the current gradient with a fixed reference."""
import math

import torch
from torch.func import functional_call
from torch.nn import functional as F


# L2 distance in parameter space on each side of the central difference. One
# scalar for the entire gradient preserves its direction across parameter groups.
PROBE_RADIUS = 0.25


@torch.compile(dynamic=False, fullgraph=True)
def _probe_pair(weight, gradient, scale, dtype):
    # Accumulate the displacement before the ordinary forward-precision cast.
    shift = gradient * scale
    return (weight + shift).to(dtype), (weight - shift).to(dtype)


@torch.compile(dynamic=False, fullgraph=True)
def _relative_ascent(embeddings, plus, minus, strength, scale):
    # The positive denominator 2h cancels in the per-example normalization.
    q = plus.float() - minus.float()
    dims = (-2, -1)
    norm = torch.linalg.vector_norm(q, dim=dims, keepdim=True)
    radius = strength * torch.linalg.vector_norm(embeddings.float(), dim=dims, keepdim=True)
    return torch.where(scale == 0, 0., q * (radius / torch.where(norm == 0, 1., norm)))


class GradientAlignment:
    def __init__(self, strength):
        if not math.isfinite(strength) or strength <= 0:
            raise ValueError('Input perturbation strength must be finite and positive')
        self.strength = strength

    @torch.no_grad()
    def probes(self, model, reference, radius=PROBE_RADIUS):
        """Prepare two frozen parameter sets once for all microbatches of an update."""
        if not reference:
            return None
        norms = torch._foreach_norm(list(reference.values()), 2, dtype=torch.float32)
        length = torch.linalg.vector_norm(torch.stack(norms))
        if not torch.isfinite(length):
            raise FloatingPointError('Nonfinite alignment reference gradient')
        scale = torch.where(length > 0, radius / length, 0.)
        plus, minus = {}, {}
        for name, weight in model.named_parameters():
            if name != 'wte.weight':
                plus[name], minus[name] = _probe_pair(weight.detach(), reference[name], scale, model.wte.weight.dtype)
        return plus, minus, scale, reference['wte.weight']

    def perturbation(self, model, ids, targets, embeddings, probes):
        plus, minus, scale, lookup_gradient = probes
        # The input table participates in the reference. Shift only the looked-up
        # rows, including repeated IDs, without materializing two full tables.
        lookup_direction = F.embedding(ids, lookup_gradient)
        base = embeddings.detach()
        left, right = _probe_pair(base.float(), lookup_direction.float(), scale, base.dtype)

        def input_gradient(weights, values):
            values.requires_grad_(True)
            loss = functional_call(model, weights, (ids, targets), dict(input_embeddings=values))
            return torch.autograd.grad(loss, values)[0]

        pos = input_gradient(plus, left)
        neg = input_gradient(minus, right)
        return _relative_ascent(base, pos, neg, self.strength, scale).detach()


class LookaheadDataOptimization(GradientAlignment):
    def __init__(self, strength, steps, *, optimizer_aware=False):
        super().__init__(strength)
        self.steps = steps
        self.optimizer_aware = optimizer_aware
        self.cached_step = None
        self.cached_batch = None

    def prepare_step(self, model, data, step, rows, microbatch, optimizer=None):
        """Return current tokens and frozen probes evaluated at this step's weights."""
        if not 0 <= step < self.steps:
            raise IndexError('Lookahead index outside the training budget')
        current = (self.cached_batch if self.cached_step == step else
                   data.batch('train', step * rows, rows))
        if step + 1 == self.steps:
            self.cached_step = self.cached_batch = None
            return current, None
        following = data.batch('train', (step + 1) * rows, rows)
        self.cached_step, self.cached_batch = step + 1, following
        reference = self.reference_gradient(model, following, microbatch)
        if self.optimizer_aware:
            from nanochat.optimizer_aware import exact_probes, optimizer_reference
            clean = self.reference_gradient(model, current, microbatch)
            reference, _, _ = optimizer_reference(model, optimizer, clean, reference, current[0])
            return current, exact_probes(model, reference)
        return current, self.probes(model, reference)

    def perturbation(self, model, ids, targets, embeddings, probes):
        if self.optimizer_aware:
            from nanochat.optimizer_aware import exact_perturbation
            return exact_perturbation(model, ids, targets, embeddings, probes, self.strength)
        return super().perturbation(model, ids, targets, embeddings, probes)

    @staticmethod
    def reference_gradient(model, batch, microbatch):
        # Use the same loss scaling and accumulation dtype as the real packed
        # update. Only autograd's gradients are populated, never optimizer state.
        x, y = batch
        count = len(x) // microbatch
        if count < 1 or len(x) % microbatch:
            raise ValueError('The next batch must contain whole microbatches')
        model.zero_grad(set_to_none=True)
        try:
            for start in range(0, len(x), microbatch):
                sl = slice(start, start + microbatch)
                (model(x[sl], y[sl]) / count).backward()
            return {name: p.grad.detach() for name, p in model.named_parameters()}
        finally:
            model.zero_grad(set_to_none=True)
