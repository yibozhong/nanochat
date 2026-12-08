"""Causal token-local binary transitions along the depth of a residual network."""
import torch


def lexical_odds(prior_logit):
    return prior_logit.float().clamp(-12., 12.).exp()


class _BeliefUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, evidence, prior_odds, raw_rate):
        h = hidden.float().clamp(-16., 16.)
        odds = h.exp()
        rate = .02 + .46*raw_rate.float().sigmoid()
        transfer = rate * (prior_odds - odds) / (1 + prior_odds)
        correction = torch.log1p(transfer / odds) - torch.log1p(-transfer)
        # Recompute the two transition probabilities in the backward pass.
        ctx.save_for_backward(hidden, prior_odds, raw_rate)
        return (h + correction + evidence.float()).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, prior_odds, raw_rate = ctx.saved_tensors
        h = hidden.float()
        odds = h.clamp(-16., 16.).exp()
        fraction = raw_rate.float().sigmoid()
        rate = .02 + .46*fraction
        transfer = rate * (prior_odds - odds) / (1 + prior_odds)
        # p'=(odds+transfer)/(1+odds), 1-p'=(1-transfer)/(1+odds).
        scaled = grad_output.float() / ((odds + transfer)*(1 - transfer))
        ratio = (1 + odds) / (1 + prior_odds)
        grad_h = scaled*(1 - rate)*odds*((h >= -16.) & (h <= 16.))
        grad_prior_odds = scaled*rate*ratio.square()
        grad_rate = scaled*(prior_odds - odds)*ratio
        grad_raw = (grad_rate*(.46*fraction*(1 - fraction))).sum_to_size(raw_rate.shape)
        return grad_h.to(hidden.dtype), grad_output, grad_prior_odds, grad_raw


def belief_step(hidden, evidence, prior_logit, raw_rate):
    return belief_update(hidden, evidence, lexical_odds(prior_logit), raw_rate)


belief_update = _BeliefUpdate.apply
