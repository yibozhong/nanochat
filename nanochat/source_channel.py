"""Decode the sender of a depth message from its receiver label."""
import torch
import triton
import triton.language as tl


@triton.jit
def _channel(X, token, n):
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    s = tl.load(X + (token*n+i[:, None])*16+j[None, :], i[:, None] < n, 0.)
    shifted = s-tl.max(s, 1)[:, None]
    logw = shifted-tl.log(tl.sum(tl.exp(shifted), 1))[:, None]
    return logw, tl.exp(logw)


@triton.jit
def _prior(score, i, n):
    v = tl.where(i < n, score, -float("inf"))
    ex = tl.exp(v-tl.max(v, 0))
    return ex/tl.sum(ex, 0)


@triton.jit
def _forward(X, History, Out, n, r):
    token = tl.program_id(0)
    i = tl.arange(0, 16)
    logw, w = _channel(X, token, n)
    bias = tl.full((16,), 0., tl.float32)
    for k in tl.static_range(4):
        p = _prior(bias, i, n)
        tl.store(History+(token*4+k)*n+i, p, i < n)
        marginal = tl.sum(p[:, None]*w, 0)
        bias += tl.sum(w*(logw-tl.log(marginal)[None, :]), 1)
    current = tl.sum(tl.where(i[None, :] == r, logw, 0.), 1)
    tl.store(Out+token*n+i, _prior(bias+current, i, n), i < n)


@triton.jit
def _backward(X, History, Out, G, Grad, n, r):
    token = tl.program_id(0)
    i = tl.arange(0, 16)
    logw, w = _channel(X, token, n)
    g = tl.load(G+token*n+i, i < n, 0.)
    a = tl.load(Out+token*n+i, i < n, 0.)
    db = a*(g-tl.sum(g*a, 0))
    dl = tl.where(i[None, :] == r, db[:, None], 0.)
    for k in tl.static_range(4):
        p = tl.load(History+(token*4+3-k)*n+i, i < n, 0.)
        m = tl.sum(p[:, None]*w, 0)
        dm = -tl.sum(db[:, None]*w, 0)/m
        dl += w*(db[:, None]*(1.+logw-tl.log(m)[None, :])+p[:, None]*dm[None, :])
        dp = tl.sum(w*dm[None, :], 1)
        db += p*(dp-tl.sum(p*dp, 0))
    ds = dl-w*tl.sum(dl, 1)[:, None]
    tl.store(Grad+(token*n+i[:, None])*16+i[None, :], ds, i[:, None] < n)


class _Decode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, reader):
        n = scores.shape[-2]
        tokens = scores.numel()//(n*16)
        x = scores.contiguous()
        history = scores.new_empty(tokens, 4, n)
        out = scores.new_empty(scores.shape[:-1])
        _forward[(tokens,)](x, history, out, n, reader, num_warps=1)
        ctx.save_for_backward(x, history, out)
        ctx.reader = reader
        return out

    @staticmethod
    def backward(ctx, grad):
        x, history, out = ctx.saved_tensors
        ds = torch.empty_like(x)
        _backward[(history.size(0),)](x, history, out, grad.contiguous(), ds,
                                      x.shape[-2], ctx.reader, num_warps=1)
        return ds, None


def encode(x, controls):
    u = x.float()
    u = u * torch.rsqrt(u.square().mean(-1, keepdim=True)+.0025)
    return 6.*torch.tanh((u @ controls.T)/6.)


def _iterations(scores, reader, rounds, entropy=False, stats=None):
    """Separate eager path for evaluation, interventions and statistics."""
    logw = scores.log_softmax(-1)
    w = logw.exp()
    n = w.shape[-2]
    b = torch.zeros_like(w[..., 0])
    for k in range(rounds+1):
        p = b.softmax(-1)
        m = (p.unsqueeze(-1)*w).sum(-2, keepdim=True)
        if entropy:
            m = torch.full_like(m, 1./16)
        kl = (w*(logw-m.log())).sum(-1)
        if not k:
            initial = (p*kl).sum(-1)
        if k < rounds:
            b = b + kl
    a = (b+logw[..., reader]).softmax(-1)
    if stats is not None:
        info = (p*kl).sum(-1)
        flat = logw[..., reader].softmax(-1)
        stats[0].add_(initial.sum())
        stats[1].add_(info.sum())
        stats[2].add_((kl.amax(-1)-info).sum())
        stats[3].add_((a-flat).abs().sum()*.5)
        stats[4].add_((p-1./n).abs().sum()*.5)
    return a


def weights(scores, reader, mode='full', stats=None):
    assert scores.shape[-1] == 16 and 2 <= scores.shape[-2] <= 9
    assert scores.dtype == torch.float32 and 0 <= reader < 16
    if mode == 'direct':
        return scores[..., reader].softmax(-1)
    if mode == 'past':
        if reader > 1:
            shifted = [row[..., :reader].roll(i, -1) for i, row in enumerate(scores.unbind(-2))]
            scores = torch.cat((torch.stack(shifted, -2), scores[..., reader:]), -1)
        mode = 'full'
    if mode == 'full':
        if stats is not None:
            with torch.no_grad():
                _iterations(scores, reader, 4, stats=stats)
        return _Decode.apply(scores, reader)
    if mode not in ('flat', 'entropy', 'eight'):
        raise ValueError(mode)
    return _iterations(scores, reader, {'flat': 0, 'eight': 8, 'entropy': 4}[mode], mode == 'entropy')


def mix(values, prob):
    # n restores the scale of vanilla at initialization, including in its adjoint.
    n = len(values)
    x = torch.stack(values, dim=-2).reshape(-1, n, values[0].size(-1))
    coeff = (n*prob).to(x.dtype).reshape(-1, 1, n)
    return torch.bmm(coeff, x).view_as(values[0])


def read(values, codes, reader, mode, stats):
    history = torch.stack(codes, dim=-2)
    row = stats[reader] if stats is not None else None
    return mix(values, weights(history, reader, mode, row))
