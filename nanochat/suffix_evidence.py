"""A causal suffix predictor whose local odds track its past performance against the LM."""
import math

import torch
from torch import nn
from torch.nn import functional as F


COPY_FRACTION = 0.85
LOG_COPY = math.log(COPY_FRACTION)
LOG_BASE = math.log1p(-COPY_FRACTION)


def previous_matches(key):
    """Preceding equal-key position, or -1, independently in each row."""
    order = key.argsort(dim=1, stable=True)
    ordered_keys = key.gather(1, order)
    preceding = torch.where(ordered_keys[:, 1:] == ordered_keys[:, :-1], order[:, :-1], -1)
    return torch.empty_like(order).scatter(1, order, F.pad(preceding, (1, 0), value=-1))


def suffix_evidence(ids, observed_logp, vocab_size):
    """Use only continuations already visible in the prefix ending at each position."""
    length = ids.size(1)
    positions = torch.arange(length, device=ids.device).expand_as(ids)
    key = ids.long()
    continuations = F.pad(ids[:, 1:], (0, 1))
    candidate = torch.zeros_like(key)
    order = torch.zeros_like(key)
    evidence = torch.zeros_like(observed_logp)
    # Vocab IDs fit exactly in a signed 64-bit integer for three base-V digits.
    for k in (1, 2, 3):
        if k > 1:
            key = F.pad(key[:, :-1], (1, 0)) * vocab_size + ids
        prev = previous_matches(torch.where(positions >= k - 1, key, -1))
        prev = torch.where(positions >= k - 1, prev, -1)
        last_candidate = continuations.gather(1, prev.clamp_min(0))
        # Score that predictor retrospectively only at *past* positions. The
        # last (unrevealed) continuation can never enter an earlier query.
        log_gain = torch.where(
            continuations == last_candidate,
            torch.logaddexp(torch.full_like(evidence, LOG_BASE), LOG_COPY - observed_logp),
            LOG_BASE)
        log_gain = torch.where(prev >= 0, log_gain, 0.)
        local = torch.zeros_like(evidence)
        pointer = prev
        for _ in range(3):
            index = pointer.clamp_min(0)
            local = local + torch.where(pointer >= 0, log_gain.gather(1, index), 0.)
            pointer = torch.where(pointer >= 0, prev.gather(1, index), -1)
        has_match = prev >= 0
        candidate = torch.where(has_match, last_candidate, candidate)
        order = torch.where(has_match, k, order)
        evidence = torch.where(has_match, local, evidence)
    return candidate, order, evidence


class SuffixEvidenceHead(nn.Module):
    def __init__(self, width, vocab_size):
        super().__init__()
        if vocab_size**3 > 2**63:
            raise ValueError('Three token IDs must fit in one signed 64-bit key')
        self.vocab_size = vocab_size
        self.context_weight = nn.Parameter(torch.zeros(width))
        self.prior_logits = nn.Parameter(torch.tensor([math.log(p/(1-p)) for p in (.025, .20, .60)]))
        self.match = suffix_evidence

    def _weights(self, h, ids, observed, *, incremental=False):
        match = suffix_evidence if incremental else self.match
        candidate, order, evidence = match(ids, observed.detach(), self.vocab_size)
        span = slice(-h.size(1), None)
        order = order[:, span]
        context_logit = F.linear(h, self.context_weight.to(h.dtype)).float() / math.sqrt(h.size(-1))
        z = self.prior_logits[(order-1).clamp_min(0)] + context_logit + evidence[:, span]
        present = order > 0
        weight = torch.where(present, COPY_FRACTION * z.sigmoid(), 0.)
        return candidate[:, span], weight, LOG_COPY + F.logsigmoid(z), present

    def loss(self, ids, h, w, targets, reduction):
        from cut_cross_entropy import linear_cross_entropy
        valid = targets != -100
        base_ce, lse = linear_cross_entropy(h, w, targets.masked_fill(~valid, 0), softcap=15., reduction='none',
            return_lse=True, filter_eps=None, filter_e_grad=False, filter_c_grad=False,
            accum_e_fp32=True, accum_c_fp32=True)
        with torch.no_grad():
            # Historical observations always come from the input prefix, including when
            # callers pass masked or counterfactual labels. LSE is label independent.
            known = (h[:, :-1].float() * w[ids[:, 1:]].float()).sum(-1)
            observed = F.pad(15 * (known/15).tanh() - lse[:, :-1].float(), (0, 1))
        candidate, weight, log_copy, present = self._weights(h, ids, observed)
        log_base = torch.log1p(-weight) - base_ce
        log_extra = torch.where(present & (targets == candidate), log_copy, -torch.inf)
        losses = torch.where(valid, -torch.logaddexp(log_base, log_extra), 0.)
        if reduction == 'none':
            return losses
        if reduction == 'sum':
            return losses.sum()
        if reduction == 'mean':
            return losses.sum() / valid.sum()
        raise ValueError(f'Unknown loss reduction {reduction!r}')

    def log_probs(self, ids, h, base_logits, cache):
        base = F.log_softmax(base_logits, dim=-1)
        observed = base[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        if cache is not None:
            old = cache.suffix_history
            if old is not None:
                old_ids, old_observed, old_last = old
                bridge = old_last.gather(-1, ids[:, :1])
                ids = torch.cat((old_ids, ids), dim=1)
                observed = torch.cat((old_observed, bridge, observed), dim=1)
            cache.suffix_history = (ids.detach(), observed.detach(), base[:, -1].detach().clone())
        candidate, weight, log_copy, present = self._weights(h, ids, F.pad(observed, (0, 1)), incremental=cache is not None)
        result = base + torch.log1p(-weight).unsqueeze(-1)
        index = candidate.unsqueeze(-1)
        special = torch.logaddexp(result.gather(-1, index).squeeze(-1), torch.where(present, log_copy, -torch.inf))
        return result.scatter(-1, index, special.unsqueeze(-1))
