"""Query rotary phases measured from both this position and the last identical token."""
import torch


def mention_positions(ids):
    """Latest strictly earlier occurrence per row and position; a first mention uses itself."""
    order = ids.argsort(dim=1, stable=True)
    grouped = ids.gather(1, order)
    previous = torch.where(grouped[:, 1:] == grouped[:, :-1], order[:, :-1], order[:, 1:])
    origins = torch.cat((order[:, :1], previous), dim=1)
    return torch.empty_like(order).scatter_(1, order, origins)


def query_rotations(ids, cos, sin, start=0, cache=None):
    prefix = None if cache is None else cache.mention_ids
    if start != (prefix.size(1) if prefix is not None else 0):
        raise ValueError('Mention history and KV position differ')
    if prefix is not None and ids.size(1) == 1:
        positions = torch.arange(start, device=ids.device)
        last = torch.where(prefix == ids, positions, -1).amax(dim=1, keepdim=True)
        anchors = torch.where(last >= 0, last, start)
        history = torch.cat((prefix, ids), dim=1)
    else:
        history = ids if prefix is None else torch.cat((prefix, ids), dim=1)
        anchors = mention_positions(history)[:, start:]
    if cache is not None:
        cache.mention_ids = history.detach().clone() if prefix is None else history

    # Interleave both origins across the frequency spectrum in every head.
    def phases(table):
        current = table[:, start:start + ids.size(1), :, ::2].expand(ids.size(0), -1, -1, -1)
        previous = table[0, :, :, 1::2][anchors]
        return torch.stack((current, previous), dim=-1).flatten(-2)

    return phases(cos), phases(sin)
