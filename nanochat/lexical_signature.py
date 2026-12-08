"""Three-token lexical value composition in a two-step nilpotent group."""
import torch
from torch.nn import functional as F


def phrase_values(values):
    """Compose the three visible lexical increments ending at every position."""
    width = values.size(-1)
    features = values.float().unflatten(-1, (width//8, 8))
    older = F.pad(features, (0, 0, 0, 0, 2, 0))[:, :-2] * .25
    previous = F.pad(features, (0, 0, 0, 0, 1, 0))[:, :-1] * .5
    # The central four coordinates are Lie-algebra coordinates. Their ordered
    # product acquires half the signed area of each pair of horizontal steps.
    old_p, old_q = older[..., :2], older[..., 2:4]
    prev_p, prev_q = previous[..., :2], previous[..., 2:4]
    p, q = features[..., :2], features[..., 2:4]
    def outer(left, right):
        return left.unsqueeze(-1) * right.unsqueeze(-2)
    area = (outer(old_p, prev_q) - outer(prev_p, old_q)
            + outer(old_p+prev_p, q) - outer(p, old_q+prev_q)).flatten(-2)
    total = features + previous + older
    out = torch.cat((total[..., :4], total[..., 4:] + .5*area), -1)
    return out.flatten(-2).to(values.dtype)
