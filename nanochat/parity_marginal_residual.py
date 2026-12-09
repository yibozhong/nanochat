"""Read joint evidence for groups of four binary feature signs."""
import torch


def parity_read(fields, mode='even'):
    z = fields if fields.dtype == torch.float64 else fields.float()
    group = z.unflatten(-1, (-1, 4))
    scale = (1 + group.square().mean(-1, keepdim=True)).sqrt()
    means = (group / scale).tanh()
    if mode == 'independent':
        return (scale * means).flatten(-2)
    if mode not in ('even', 'odd'):
        raise ValueError(f'Unknown parity condition: {mode}')
    a, b, c, d = means.unbind(-1)
    ab, cd = a * b, c * d
    others = torch.stack((b * cd, a * cd, d * ab, c * ab), dim=-1)
    product = (ab * cd).unsqueeze(-1)
    if mode == 'odd':
        product, others = -product, -others
    return ((scale / (1 + product)) * (means + others)).flatten(-2)


def parity_write(embedding, fields, update, mode='even'):
    fields = fields + update
    h = embedding + parity_read(fields, mode)
    return h.to(update.dtype), fields
