"""Infer the binding of two FFN detector bundles from revealed feature transitions."""
import math

import torch


BUNDLE = 16
WINDOW = 4
PRIOR_HALF_LOG_ODDS = math.log(3.) / 2


def bind_activations(preactivation, mode='history', history=None, *, save_history=False):
    """Return the usual squared ReLU activations with posterior-averaged detector bindings."""
    groups = preactivation.unflatten(-1, (-1, 4, BUNDLE))
    a, b, c, d = groups.unbind(-2)
    dtype = torch.float64 if groups.dtype == torch.float64 else torch.float32
    scale = (2 * BUNDLE) ** -.5
    detector = ((a.sum(-1, dtype=dtype) - b.sum(-1, dtype=dtype)) * scale).tanh()
    outcome = ((c.sum(-1, dtype=dtype) - d.sum(-1, dtype=dtype)) * scale).tanh()
    signatures = torch.stack((detector, outcome), -1)
    if history is None:
        history = signatures.new_zeros(signatures.size(0), WINDOW, signatures.size(2), 2)
    joined = torch.cat((history, signatures), 1)
    length = preactivation.size(1)
    if mode == 'fixed':
        binding = .5
    elif mode in ('history', 'reverse'):
        # Each edge into j is observable when reading j. Missing left edges vote zero.
        predictors = joined[:, :-1, :, 0]
        outcomes = joined[:, 1:, :, 1]
        evidence = torch.atanh(.5 * predictors * outcomes)
        observed = sum(evidence[:, lag:lag+length] for lag in range(WINDOW))
        signed_evidence = observed if mode == 'history' else -observed
        binding = (PRIOR_HALF_LOG_ODDS + signed_evidence).tanh().unsqueeze(-1)
    else:
        raise ValueError(f'Unknown FFN binding rule: {mode}')
    first, second, report_a, report_b = groups.relu().square().unbind(-2)
    transfer = ((1 - binding) * .5) * (second.to(dtype) - first.to(dtype))
    values = torch.stack(((first + transfer).to(groups.dtype), (second - transfer).to(groups.dtype),
                          report_a, report_b), -2).reshape_as(preactivation)
    tail = joined[:, -WINDOW:].detach().clone() if save_history else None
    return values, tail
