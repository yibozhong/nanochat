"""Deposit a write at its two neighboring deadlines, with the transpose gather in backward."""
import torch
import triton
import triton.language as tl


@triton.jit
def _select(slots, index):
    address = slots[0].to(tl.int64)
    for j in tl.static_range(1, len(slots)):
        address = tl.where(index == j, slots[j].to(tl.int64), address)
    return address.to(tl.pointer_type(tl.float32))


@triton.jit
def _schedule(M, L, slots, DM, DL, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offsets = row*WIDTH + col
    span = tl.load(L+row)
    low = tl.floor(span).to(tl.int32)-1
    frac = span-(low+1)
    first = _select(slots, low) + offsets
    second = _select(slots, low+1) + offsets
    m = tl.load(M+offsets, col<WIDTH, 0.).to(tl.float32)
    g0 = tl.load(first, (low<len(slots)) & (col<WIDTH), 0.)
    g1 = tl.load(second, (low+1<len(slots)) & (col<WIDTH), 0.)
    if BACKWARD:
        tl.store(DM+offsets, g0*(1.-frac)+g1*frac, col<WIDTH)
        # At an integer use the right derivative, including the next, currently zero, share.
        tl.store(DL+row, tl.sum(m*(g1-g0),0))
    else:
        tl.store(first, g0 + m*(1.-frac), (low<len(slots)) & (col<WIDTH))
        tl.store(second, g1 + m*frac, (low+1<len(slots)) & (col<WIDTH))


class Schedule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, medium, life, *slots):
        medium = medium.contiguous()
        rows, width = medium.numel()//medium.size(-1), medium.size(-1)
        _schedule[(rows,)](medium, life, slots, medium, life, width, triton.next_power_of_2(width), False,
                           num_warps=4)
        ctx.mark_dirty(*slots)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(medium, life)
        return slots

    @staticmethod
    def backward(ctx, *grads):
        medium, life = ctx.saved_tensors
        if not any(g is not None for g in grads):
            return None, None, *grads
        zero = torch.zeros_like(medium, dtype=torch.float32) if any(g is None for g in grads) else None
        slots = tuple(zero if g is None else g.contiguous() for g in grads)
        dm, dl = torch.empty_like(medium), torch.empty_like(life)
        rows, width = medium.numel()//medium.size(-1), medium.size(-1)
        _schedule[(rows,)](medium, life, slots, dm, dl, width, triton.next_power_of_2(width), True,
                           num_warps=4)
        # Every future slot is an additive accumulator, with identity Jacobian to its old value.
        return dm, dl, *grads
