"""Channel-normalized causal attention on B,T,H,D tensors.

For each row, P = exp(score - row_max), Z = P @ G, Y = (P @ (G*V)) / Z.
A query gate mixes the vanilla and key-gated unnormalized moments before
division. Backward saves one extra per-query slope for its channel-wise VJP.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _load(ptr, rows, cols, length: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr):
    index = rows[:, None] * (heads * dim) + cols[None, :]
    return tl.load(ptr + index, (rows[:, None] < length) & (cols[None, :] < dim), other=0)


@triton.jit
def _store(ptr, rows, cols, value, length: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr):
    index = rows[:, None] * (heads * dim) + cols[None, :]
    tl.store(ptr + index, value, (rows[:, None] < length) & (cols[None, :] < dim))


@triton.jit
def _scores(q, k, i, j, shift: tl.constexpr, nk: tl.constexpr, window: tl.constexpr, scale2: tl.constexpr):
    s = tl.dot(q, tl.trans(k)) * scale2
    distance = i[:, None] + shift - j[None, :]
    allowed = (distance >= 0) & (j[None, :] < nk)
    if window >= 0:
        allowed = allowed & (distance <= window)
    return tl.where(allowed, s, -float('inf'))


@triton.jit
def _forward_kernel(
    Q,
    K,
    V,
    G,
    U,
    Y,
    MAX,
    INV,
    SLOPE,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
    SU: tl.constexpr,
    QUERY_GATE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    SAVE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BD: tl.constexpr,
):
    block, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // HQ, bh % HQ
    kh = h // (HQ // HK)
    i = block * M + tl.arange(0, M)
    c = tl.arange(0, BD)
    q = _load(Q + b * SQ + h * D, i, c, NQ, HQ, D)
    pivot = tl.full((M,), -float('inf'), tl.float32)
    num = tl.full((M, BD), 0, tl.float32)
    den = tl.full((M, BD), 0, tl.float32)
    if QUERY_GATE:
        base = tl.full((M, BD), 0, tl.float32)
        mass = tl.full((M,), 0, tl.float32)
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(0, (block * M + NK - NQ - WINDOW) // N * N)
    hi = tl.minimum(NK, (block + 1) * M + NK - NQ)
    for start in range(lo, hi, N):
        j = start + tl.arange(0, N)
        k = _load(K + b * SK + kh * D, j, c, NK, HK, D)
        s = _scores(q, k, i, j, NK - NQ, NK, WINDOW, SCALE * 1.4426950408889634)
        new_pivot = tl.maximum(pivot, tl.max(s, 1))
        safe = tl.where(new_pivot == -float('inf'), 0.0, new_pivot)
        alpha = tl.exp2(pivot - safe)
        p = tl.exp2(s - safe[:, None]).to(q.dtype)
        g = _load(G + b * SG + kh * D, j, c, NK, HK, D)
        v = _load(V + b * SV + kh * D, j, c, NK, HK, D)
        gv = (g.to(tl.float32) * v.to(tl.float32)).to(q.dtype)
        num = tl.dot(p, gv, num * alpha[:, None])
        den = tl.dot(p, g.to(q.dtype), den * alpha[:, None])
        if QUERY_GATE:
            base = tl.dot(p, v, base * alpha[:, None])
            mass = mass * alpha + tl.sum(p.to(tl.float32), 1)
        pivot = new_pivot
    dst = (b * NQ * HQ + h) * D
    if QUERY_GATE:
        select = _load(U + b * SU + h * D, i, c, NQ, HQ, D).to(tl.float32)
        # P is unnormalized. Both moments mix with the same per-query coefficient.
        z = (1.0 - select) * mass[:, None] + select * den
        y = ((1.0 - select) * base + select * num) / z
        if SAVE:
            slope = ((num - base) - y * (den - mass[:, None])) / z
            _store(SLOPE + dst, i, c, slope, NQ, HQ, D)
        den = z
    else:
        y = num / den
    _store(Y + dst, i, c, y, NQ, HQ, D)
    if SAVE:
        tl.store(MAX + bh * NQ + i, pivot, i < NQ)
        _store(INV + dst, i, c, 1.0 / den, NQ, HQ, D)


@triton.jit
def _adjoints(DY, Y, INV, i, c, NQ: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr):
    u = _load(DY, i, c, NQ, HQ, D).to(tl.float32) * _load(INV, i, c, NQ, HQ, D)
    w = -u * _load(Y, i, c, NQ, HQ, D).to(tl.float32)
    return u, w


@triton.jit
def _score_grad(u, w, gv, g):
    # Quotient rule. The row shift has zero total derivative.
    return tl.dot(u, tl.trans(gv)) + tl.dot(w, tl.trans(g))


@triton.jit
def _dq_kernel(
    Q,
    K,
    V,
    G,
    U,
    Y,
    MAX,
    INV,
    DY,
    DQ,
    SLOPE,
    DU,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
    SU: tl.constexpr,
    QUERY_GATE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BD: tl.constexpr,
):
    block, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // HQ, bh % HQ
    kh = h // (HQ // HK)
    i = block * M + tl.arange(0, M)
    c = tl.arange(0, BD)
    dst = (b * NQ * HQ + h) * D
    q = _load(Q + b * SQ + h * D, i, c, NQ, HQ, D)
    u, w = _adjoints(DY + dst, Y + dst, INV + dst, i, c, NQ, HQ, D)
    if QUERY_GATE:
        select = _load(U + b * SU + h * D, i, c, NQ, HQ, D).to(tl.float32)
        base_u = (u * (1.0 - select)).to(q.dtype)
        base_w = tl.sum(w * (1.0 - select), 1)
        u, w = u * select, w * select
        du = _load(DY + dst, i, c, NQ, HQ, D).to(tl.float32) * _load(SLOPE + dst, i, c, NQ, HQ, D)
        _store(DU + dst, i, c, du, NQ, HQ, D)
    pivot = tl.load(MAX + bh * NQ + i, i < NQ, other=0.0)
    dq = tl.full((M, BD), 0, tl.float32)
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(0, (block * M + NK - NQ - WINDOW) // N * N)
    for start in range(lo, tl.minimum(NK, (block + 1) * M + NK - NQ), N):
        j = start + tl.arange(0, N)
        k = _load(K + b * SK + kh * D, j, c, NK, HK, D)
        g = _load(G + b * SG + kh * D, j, c, NK, HK, D)
        v = _load(V + b * SV + kh * D, j, c, NK, HK, D)
        p = tl.exp2(_scores(q, k, i, j, NK - NQ, NK, WINDOW, SCALE * 1.4426950408889634) - pivot[:, None])
        gv = (g.to(tl.float32) * v.to(tl.float32)).to(q.dtype)
        dp = _score_grad(u.to(q.dtype), w.to(q.dtype), gv, g.to(q.dtype))
        if QUERY_GATE:
            dp += tl.dot(base_u, tl.trans(v)) + base_w[:, None]
        ds = p * dp
        dq = tl.dot(ds.to(q.dtype), k, dq)
    _store(DQ + dst, i, c, dq * SCALE, NQ, HQ, D)


@triton.jit
def _dkvg_kernel(
    Q,
    K,
    V,
    G,
    U,
    Y,
    MAX,
    INV,
    DY,
    DK,
    DV,
    DG,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
    SU: tl.constexpr,
    QUERY_GATE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BD: tl.constexpr,
):
    block, bh = tl.program_id(0), tl.program_id(1)
    b, kh = bh // HK, bh % HK
    j = block * N + tl.arange(0, N)
    c = tl.arange(0, BD)
    k = _load(K + b * SK + kh * D, j, c, NK, HK, D)
    v = _load(V + b * SV + kh * D, j, c, NK, HK, D)
    g = _load(G + b * SG + kh * D, j, c, NK, HK, D)
    gv = (g.to(tl.float32) * v.to(tl.float32)).to(k.dtype)
    dk = tl.full((N, BD), 0, tl.float32)
    d_num = tl.full((N, BD), 0, tl.float32)
    d_den = tl.full((N, BD), 0, tl.float32)
    if QUERY_GATE:
        d_base = tl.full((N, BD), 0, tl.float32)
    lo = tl.maximum(0, (block * N - (NK - NQ)) // M * M)
    hi = NQ
    if WINDOW >= 0:
        hi = tl.minimum(NQ, (block + 1) * N - (NK - NQ) + WINDOW)
    for group in range(HQ // HK):
        h = kh * (HQ // HK) + group
        dst = (b * NQ * HQ + h) * D
        for start in range(lo, hi, M):
            i = start + tl.arange(0, M)
            q = _load(Q + b * SQ + h * D, i, c, NQ, HQ, D)
            u, w = _adjoints(DY + dst, Y + dst, INV + dst, i, c, NQ, HQ, D)
            pivot = tl.load(MAX + (b * HQ + h) * NQ + i, i < NQ, other=0.0)
            if QUERY_GATE:
                # Keep the tile key-major through the score and gradient GEMMs.
                # This avoids transposing four live accumulator layouts on Hopper.
                distance = i[None, :] + NK - NQ - j[:, None]
                allowed = (distance >= 0) & (i[None, :] < NQ) & (j[:, None] < NK)
                if WINDOW >= 0:
                    allowed = allowed & (distance <= WINDOW)
                scores_t = tl.dot(k, tl.trans(q)) * (SCALE * 1.4426950408889634)
                p_t = tl.where(allowed, tl.exp2(scores_t - pivot[None, :]), 0.0)
                select = _load(U + b * SU + h * D, i, c, NQ, HQ, D).to(tl.float32)
                base_u = (u * (1.0 - select)).to(k.dtype)
                base_w = tl.sum(w * (1.0 - select), 1)
                u, w = u * select, w * select
                dp_t = _score_grad(gv, g.to(k.dtype), u.to(k.dtype), w.to(k.dtype))
                dp_t += tl.dot(v, tl.trans(base_u)) + base_w[None, :]
                pt = p_t.to(k.dtype)
                ds_t = (p_t * dp_t).to(k.dtype)
                d_base = tl.dot(pt, base_u, d_base)
            else:
                scores = _scores(q, k, i, j, NK - NQ, NK, WINDOW, SCALE * 1.4426950408889634)
                p = tl.where(i[:, None] < NQ, tl.exp2(scores - pivot[:, None]), 0.0)
                dp = _score_grad(u.to(k.dtype), w.to(k.dtype), gv, g.to(k.dtype))
                pt = tl.trans(p.to(k.dtype))
                ds_t = tl.trans((p * dp).to(k.dtype))
            dk = tl.dot(ds_t, q, dk)
            d_num = tl.dot(pt, u.to(k.dtype), d_num)
            d_den = tl.dot(pt, w.to(k.dtype), d_den)
    dst = (b * NK * HK + kh) * D
    _store(DK + dst, j, c, dk * SCALE, NK, HK, D)
    dv = d_num * g.to(tl.float32)
    if QUERY_GATE:
        dv += d_base
    _store(DV + dst, j, c, dv, NK, HK, D)
    _store(DG + dst, j, c, d_num * v.to(tl.float32) + d_den, NK, HK, D)


def _launch_args(q, k, v, g, u, window):
    return dict(
        NQ=q.size(1),
        NK=k.size(1),
        HQ=q.size(2),
        HK=k.size(2),
        D=q.size(3),
        SQ=q.stride(0),
        SK=k.stride(0),
        SV=v.stride(0),
        SG=g.stride(0),
        SU=u.stride(0) if u is not None else 0,
        QUERY_GATE=u is not None,
        WINDOW=window,
        SCALE=q.size(3) ** -0.5,
        BD=max(16, triton.next_power_of_2(q.size(3))),
    )


def _forward(q, k, v, g, u, window, save):
    b, t, h, d = q.shape
    y = torch.empty((b, t, h, d), device=q.device, dtype=q.dtype)
    pivot = torch.empty((b, h, t), device=q.device, dtype=torch.float32) if save else y
    inv = torch.empty_like(y, dtype=torch.float32) if save else y
    slope = torch.empty_like(inv) if save and u is not None else y
    _forward_kernel[(triton.cdiv(t, 64), b * h)](
        q,
        k,
        v,
        g,
        u if u is not None else q,
        y,
        pivot,
        inv,
        slope,
        **_launch_args(q, k, v, g, u, window),
        SAVE=save,
        M=64,
        N=32,
        num_warps=4,
        num_stages=2,
    )
    return y, pivot, inv, slope


class _ChannelAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, u, window):
        y, pivot, inv, slope = _forward(q, k, v, g, u, window, True)
        ctx.save_for_backward(q, k, v, g, u, y, pivot, inv, slope)
        ctx.window = window
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, g, u, y, pivot, inv, slope = ctx.saved_tensors
        dy = dy.contiguous()
        dq, dk, dv, dg = [torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v, g)]
        du = torch.empty_like(u, memory_format=torch.contiguous_format) if u is not None else None
        select = q if u is None else u
        args = _launch_args(q, k, v, g, u, ctx.window)
        b, t, h, d = q.shape
        wide_query = u is not None and d == 128
        block = 64 if wide_query else 32
        stages = 1 if wide_query else 2
        _dq_kernel[(triton.cdiv(t, block), b * h)](
            q, k, v, g, select, y, pivot, inv, dy, dq, slope, dq if du is None else du,
            **args, M=block, N=32, num_warps=4, num_stages=stages
        )
        _dkvg_kernel[(triton.cdiv(k.size(1), block), b * k.size(2))](
            q, k, v, g, select, y, pivot, inv, dy, dk, dv, dg, **args,
            M=block, N=block, num_warps=8 if wide_query else 4, num_stages=stages
        )
        return dq, dk, dv, dg, du, None


def _bthd(x):
    # A cache prefix can have padding between batches. Preserve that stride.
    _, _, h, d = x.shape
    return x if x.stride()[1:] == (h * d, d, 1) else x.contiguous()


def channel_attention(q, k, v, gate, window=-1, *, query_gate=None):
    """Bottom-right causal attention with a key gate and optional B,Tq,Hq,D query selector."""
    if (
        q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or k.shape != gate.shape
        or q.size(0) != k.size(0)
        or q.size(3) != k.size(3)
        or q.size(2) % k.size(2)
        or not 0 < q.size(1) <= k.size(1)
        or not 0 < q.size(3) <= 256
        or window < -1
    ):
        raise ValueError('Expected compatible BTHD causal Q/K/V/G tensors and a left window >= -1')
    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or any(x.device != q.device or x.dtype != q.dtype for x in (k, v))
        or gate.device != q.device
        or gate.dtype not in (q.dtype, torch.float32)
    ):
        raise ValueError('Channel attention requires CUDA BF16/FP16 Q/K/V and matching or FP32 gates')
    if query_gate is not None:
        if query_gate.shape != q.shape or query_gate.device != q.device or query_gate.dtype not in (q.dtype, torch.float32):
            raise ValueError('The query gate must match the query shape and device, with query or FP32 dtype')
        query_gate = _bthd(query_gate)
    q, k, v, gate = (_bthd(x) for x in (q, k, v, gate))
    if torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in (q, k, v, gate, query_gate)):
        return _ChannelAttention.apply(q, k, v, gate, query_gate, window)
    return _forward(q, k, v, gate, query_gate, window, False)[0]
