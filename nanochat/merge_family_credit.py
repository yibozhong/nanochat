"""Share vocabulary gradients within ordered BPE merge families before ordinary AdamW."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import torch


class MergeFamilyCredit:
    def __init__(self, parents, device):
        self.roles = []
        active = [False] * len(parents)
        for role in (0, 1):
            families = defaultdict(list)
            for token, children in enumerate(parents):
                if len(children) != 2 or any(child < -1 or child >= token for child in children):
                    raise ValueError('Invalid BPE parent rank')
                if (children[0] == -1) != (children[1] == -1):
                    raise ValueError('Both children must be present for a merged token')
                if children[role] >= 0:
                    families[children[role]].append(token)
            members, lengths = [], []
            gather = [0] * len(parents)  # Row zero in the mean table is reserved for unaffiliated tokens.
            for family in families.values():
                if len(family) < 2:
                    continue
                members.extend(family)
                lengths.append(len(family))
                for token in family:
                    gather[token] = len(lengths)
                    active[token] = True
            if lengths:
                self.roles.append(tuple(torch.tensor(v, device=device, dtype=torch.long)
                                        for v in (members, lengths, gather)))
        self.active = torch.tensor(active, device=device, dtype=torch.bool)[:, None]

    @classmethod
    def from_tokenizer(cls, metadata, vocab_size, device):
        path = Path(__file__).resolve().parents[1]/'research/merge-family-credit/families.json.gz'
        with gzip.open(path, 'rt') as f:
            mapping = json.load(f)
        parents = mapping['family_parents']
        if (mapping['tokenizer_run'] != metadata['run_id'] or mapping['dataset_revision'] != metadata['revision']
                or len(parents) != vocab_size or mapping['vocabulary_size'] != vocab_size
                or vocab_size != metadata['vocab_size']):
            raise ValueError('Merge families differ from the packed-data tokenizer')
        return cls(parents, device)

    def transform(self, gradient):
        if not self.roles:
            return gradient
        raw = gradient.float()
        mapped = raw
        for members, lengths, gather in self.roles:
            ordered = raw.index_select(0, members)
            means = torch.segment_reduce(ordered, 'mean', lengths=lengths, unsafe=True)
            extended = torch.cat((raw.new_zeros((1, raw.shape[1])), means))
            mapped = mapped + .5 * extended.index_select(0, gather)
        target_sq = raw.square().masked_fill(~self.active, 0).sum()
        mapped_sq = mapped.square().masked_fill(~self.active, 0).sum()
        # I + 0.5*(P_left + P_right) has spectrum in [1,2], so a nonzero raw
        # active gradient always yields a nonzero denominator.
        safe = torch.where(mapped_sq > 0, mapped_sq, 1.)
        scale = (target_sq / safe).sqrt()
        return torch.where(self.active, mapped * scale, raw).to(gradient.dtype)

    @torch.no_grad()
    def apply(self, model):
        for weight in (model.wte.weight, model.lm_head.weight):
            weight.grad.copy_(self.transform(weight.grad))
