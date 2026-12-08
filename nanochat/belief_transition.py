"""Causal token-local binary transitions along the depth of a residual network."""
import torch


def belief_step(hidden, evidence, prior_logit, raw_rate):
    """Reset each Bernoulli belief toward its lexical prior, then apply the likelihood ratio."""
    h = hidden.float().clamp(-16., 16.)
    a = prior_logit.float().clamp(-12., 12.)
    rate = .02 + .46*raw_rate.float().sigmoid()
    odds, prior_odds = h.exp(), a.exp()
    # The transitioned odds are (odds + transfer)/(1 - transfer).
    # Using odds differences keeps matching priors exactly stationary.
    # Both log1p arguments are >= -rate within the clamped logit domain.
    transfer = rate * (prior_odds - odds) / (1 + prior_odds)
    correction = torch.log1p(transfer / odds) - torch.log1p(-transfer)
    return (h + correction + evidence.float()).to(hidden.dtype)
