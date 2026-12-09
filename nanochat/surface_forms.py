"""Assign spelling-class mass at the last layer and its conditional form at the middle layer."""
import gzip
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class SurfaceForms(nn.Module):
    def __init__(self, vocab_size, groups):
        super().__init__()
        width = max((len(g) for g in groups), default=1)
        # Column zero is always the target itself. Encode padding as -target-1.
        table = [[i, *([-i-1] * (width-1))] for i in range(vocab_size)]
        seen = set()
        token_ids = []
        self.size_counts = {}
        for members in sorted(groups, key=len):
            if len(members) < 2 or len(set(members)) != len(members):
                raise ValueError('Expected a nontrivial class of distinct IDs')
            size = len(members)
            self.size_counts[size] = self.size_counts.get(size, 0) + 1
            for i in members:
                if not 0 <= i < vocab_size or i in seen:
                    raise ValueError('A spelling class contains an unknown or repeated token ID')
                seen.add(i)
                row = [i, *(j for j in members if j != i)]
                table[i][:len(row)] = row
                token_ids.append(i)
        self.count = len(groups)
        # Constants come from the archived tokenizer, have no optimizer state and move with the module.
        self.register_buffer('rows', torch.tensor(table, dtype=torch.int32), persistent=False)
        self.register_buffer('member_ids', torch.tensor(token_ids, dtype=torch.long), persistent=False)

    @classmethod
    def from_tokenizer(cls, vocab_size):
        path = Path(__file__).resolve().parents[1]/'research/surface-form-depth/classes.json.gz'
        doc = json.loads(gzip.decompress(path.read_bytes()))
        if (doc['tokenizer_run'], doc['vocab_size'], vocab_size) != ('eqnd6jdz', 32768, 32768):
            raise ValueError('Surface forms require the registered RustBPE vocabulary')
        return cls(vocab_size, doc['classes'])

    def conditional_ce(self, top, mid, weight, targets, reduction):
        # Keep ignored positions safe for indexing, then mask their conditional objectives.
        entries = self.rows[targets.masked_fill(targets == -100, 0)]
        valid = entries >= 0
        ids = torch.where(valid, entries, -entries-1)
        rows = weight[ids].float()

        def score(hidden):
            raw = (hidden.unsqueeze(-2).float() * rows).sum(-1)
            logits = 15 * (raw.to(hidden.dtype).float() / 15).tanh()
            # Subtract before logsumexp so a singleton has exactly zero conditional loss.
            centered = logits - logits[..., :1]
            nll = centered.masked_fill(~valid, -torch.inf).logsumexp(-1)
            nll = nll.masked_fill(targets == -100, 0.)
            if reduction == 'none':
                return nll
            total = nll.sum()
            return total if reduction == 'sum' else total / (targets != -100).sum()

        return score(top), score(mid)

    def adjust_logits(self, top_logits, mid, weight):
        if not self.count:
            return top_logits
        # Only multi-member classes require middle-layer scores at generation time.
        top = top_logits.index_select(-1, self.member_ids)
        selected = weight.index_select(0, self.member_ids)
        form = 15 * (F.linear(mid, selected).float()/15).tanh()
        # Contiguous classes of equal size permit a fixed-order reduction within each class.
        adjusted, start = [], 0
        for size, count in self.size_counts.items():
            end = start + size * count
            t = top[..., start:end].unflatten(-1, (count, size))
            m = form[..., start:end].unflatten(-1, (count, size))
            shift = t.logsumexp(-1, keepdim=True) - m.logsumexp(-1, keepdim=True)
            adjusted.append((m + shift).flatten(-2))
            start = end
        return top_logits.index_copy(-1, self.member_ids, torch.cat(adjusted, dim=-1))
