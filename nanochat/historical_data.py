"""Historical reference retained for reproducing the earlier local diagnostics."""
from nanochat.data_optimization import GradientAlignment, PROBE_RADIUS


class HistoricalDataOptimization(GradientAlignment):
    def __init__(self, strength):
        super().__init__(strength)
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

    def probes(self, model, radius=PROBE_RADIUS):
        return super().probes(model, self.previous, radius)
