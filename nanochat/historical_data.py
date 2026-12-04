"""One-step gradient alignment on the inputs of the single-GPU vanilla NTP trainer."""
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


class HistoricalDataOptimization:
    def __init__(self, strength):
        if not math.isfinite(strength) or strength <= 0:
            raise ValueError('Historical input perturbation strength must be finite and positive')
        self.strength = strength
        self.previous = {}

    def capture(self, model):
        # Single-GPU MuonAdamW reads AdamW gradients and stacks Muon gradients
        # before modifying the stack. set_to_none=True drops the owner's reference
        # on the next step, so the full, unmodified gradient needs no extra copy.
        self.previous = {name: p.grad.detach() for name, p in model.named_parameters()}

    def restore(self, model, gradients, step):
        params = dict(model.named_parameters())
        if gradients.keys() != (params.keys() if step else set()):
            raise ValueError('Incomplete historical gradient in checkpoint')
        for name, grad in gradients.items():
            if grad.shape != params[name].shape or grad.dtype != params[name].dtype:
                raise ValueError(f'Incompatible historical gradient for {name}')
        self.previous = {name: g.detach().to(params[name].device) for name, g in gradients.items()}

    @torch.no_grad()
    def probes(self, model, radius=PROBE_RADIUS):
        """Prepare two frozen parameter sets once for all microbatches of an update."""
        if not self.previous:
            return None
        norms = torch._foreach_norm(list(self.previous.values()), 2, dtype=torch.float32)
        length = torch.linalg.vector_norm(torch.stack(norms))
        scale = torch.where(length > 0, radius / length, 0.)
        plus, minus = {}, {}
        for name, weight in model.named_parameters():
            if name != 'wte.weight':
                plus[name], minus[name] = _probe_pair(weight.detach(), self.previous[name], scale, model.wte.weight.dtype)
        return plus, minus, scale

    def perturbation(self, model, ids, targets, embeddings, probes):
        plus, minus, scale = probes
        # The input table participates in g_prev. Shift only the looked-up
        # rows, including repeated IDs, without materializing two full tables.
        lookup_direction = F.embedding(ids, self.previous['wte.weight'])
        base = embeddings.detach()
        left, right = _probe_pair(base.float(), lookup_direction.float(), scale, base.dtype)

        def input_gradient(weights, values):
            values.requires_grad_(True)
            loss = functional_call(model, weights, (ids, targets), dict(input_embeddings=values))
            return torch.autograd.grad(loss, values)[0]

        pos = input_gradient(plus, left)
        neg = input_gradient(minus, right)
        return _relative_ascent(base, pos, neg, self.strength, scale).detach()
