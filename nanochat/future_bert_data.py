"""Nonoverlapping within-row windows from the existing vanilla packed cache."""
import numpy as np
import torch

from nanochat.future_bert_protocol import HISTORY, HORIZON, WINDOW, WINDOWS_PER_ROW, OFFSET_GROUPS


def windows(rows):
    if rows.ndim != 2 or rows.shape[1] != 2049:
        raise ValueError('Expected vanilla packed 2049-ID rows')
    return rows[:, :WINDOWS_PER_ROW*WINDOW].reshape(-1, WINDOW)


def batch(data, split, start_row, nrows, device, prefix_rows=None):
    rows = data.arrays[split]
    if start_row < 0 or nrows <= 0 or start_row + nrows > len(rows):
        raise IndexError('Batch exceeds the requested split')
    block = windows(rows[start_row:start_row+nrows])
    prefix = block if prefix_rows is None else windows(rows[prefix_rows[start_row:start_row+nrows]])
    # Copy only real history and target tokens. MASK IDs are constructed by the model.
    def to_ids(array):
        return torch.from_numpy(np.array(array, dtype=np.int64, copy=True)).to(device)
    return to_ids(prefix[:, :HISTORY]), to_ids(block[:, HISTORY:])


def shuffled_prefix_rows(nrows, seed):
    if nrows < 2:
        raise ValueError('A prefix derangement needs at least two rows')
    order = np.random.default_rng(seed).permutation(nrows)
    partner = np.empty_like(order)
    partner[order] = np.roll(order, 1)
    return partner


def grouped_ce(offset_sums, examples):
    if offset_sums.shape != (HORIZON,) or examples < 1:
        raise ValueError('Expected a summed CE for every offset and at least one example')
    means = offset_sums / examples
    result = {'ce': means.mean().item()}
    for lo, hi in OFFSET_GROUPS:
        key = str(lo) if lo == hi else f'{lo}_{hi}'
        result['ce_offset_'+key] = means[lo-1:hi].mean().item()
    return result
