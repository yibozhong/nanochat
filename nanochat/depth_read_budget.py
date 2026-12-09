"""Allocate each residual write's fixed total weight across its future readers."""

import math


def bank_transfer(bank, receiver, query, future_readers, reverse):
    """Return one future reader's share of the amount borrowed by the current reader."""
    groups, channels = query.shape[-2], query.shape[-1] - 1
    values = bank.unflatten(-1, (groups, channels)).to(query.dtype)
    key_scale = (values.square().mean(-1, keepdim=True) + .05**2).rsqrt()
    content = query[..., :-1] + query[..., -1:] * receiver
    score = (values * content).sum(-1, keepdim=True) * (key_scale / math.sqrt(channels))
    log_odds = 2 * (score * .5).tanh()
    odds = (-log_odds if reverse else log_odds).exp()
    share = (odds - 1) / (future_readers + odds)
    return (share * values).flatten(-2)


def allocate(base, attention_bank, ffn_bank, query, future_readers, mode):
    """Banks hold unspent mass divided by the number of remaining readers.

    If n readers remain and o is the learned odds, today's fraction is
    o/(n-1+o). Relative to equal spending, today's read borrows n-1 times
    the transfer. Each later reader's default allocation falls by one transfer.
    The last block's carry is the final classifier read, with all mass spent.
    """
    if mode == 'plain':
        return base, base, attention_bank, ffn_bank
    receiver = base.unflatten(-1, (query.shape[-2], query.shape[-1]-1)).to(query.dtype)
    receiver = receiver * (receiver.square().mean(-1, keepdim=True) + .05**2).rsqrt()
    a = bank_transfer(attention_bank, receiver, query[0], future_readers, mode == 'reverse')
    f = bank_transfer(ffn_bank, receiver, query[1], future_readers, mode == 'reverse')
    transfer = a + f
    read = (base + future_readers * transfer).to(base.dtype)
    if mode == 'renew':
        return read, base, attention_bank, ffn_bank
    carry = (base - transfer).to(base.dtype)
    return read, carry, (attention_bank-a).to(attention_bank.dtype), (ffn_bank-f).to(ffn_bank.dtype)
