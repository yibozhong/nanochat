"""Causal token-local binary transitions along the depth of a residual network."""
import torch


def belief_step(hidden, evidence, prior_logit, raw_rate):
    """Reset each Bernoulli belief toward its lexical prior, then apply the likelihood ratio."""
    h = hidden.float().clamp(-16., 16.)
    a = prior_logit.float().clamp(-12., 12.)
    rate = .02 + .46*raw_rate.float().sigmoid()
    p, complement = h.sigmoid(), (-h).sigmoid()
    q, prior_complement = a.sigmoid(), (-a).sigmoid()
    # Compute the change from the input odds. Matching priors give an exact
    # zero correction, including for small BF16 logits. Both log1p arguments
    # are bounded below by -rate, and both denominators are strictly positive.
    correction = torch.log1p(rate * (q-p)/p) - torch.log1p(rate * (prior_complement-complement)/complement)
    return (h + correction + evidence.float()).to(hidden.dtype)
