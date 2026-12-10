"""Keep permanent writes in an orthogonal frame and temporary writes in a depth queue."""
import torch

from nanochat import frame_transport
from nanochat.writer_expiry import gate_values


def read(state, control, gains):
    h, t, near, due_two, due_three, due_four = state
    if gains is None:  # The first attention sublayer has no pending messages.
        return frame_transport.read((h, t), control)
    a, b = (1 + 2*gains.tanh()).unbind(0)
    long_read = control[0].cos()*h.float() + control[0].sin()*t.float()
    later = due_two.float() + due_three.float() + due_four.float()
    return (long_read + a*near.float() + b*later).to(h.dtype)


def normalized_read(state, control, gains, *, fused=False):
    from nanochat.gpt import norm
    h = state[0]
    if (fused and gains is not None and h.is_cuda and h.dtype == torch.bfloat16
            and (h.size(-1) & (h.size(-1)-1)) == 0):
        from nanochat.frame_expiry_triton import FrameExpiryNormalizedRead
        return FrameExpiryNormalizedRead.apply(*state, control, gains)
    return norm(read(state, control, gains))


def write(state, update, control, expiry, *, fused=False):
    h, t, _, due_two, due_three, due_four = state
    groups, width = expiry.size(0), expiry.size(-1) - 1
    if (fused and update.is_cuda and update.dtype == torch.bfloat16
            and (groups & (groups-1)) == 0 and (width & (width-1)) == 0):
        from nanochat.frame_expiry_triton import FrameExpiryWrite
        h, t, near, last = FrameExpiryWrite.apply(h, t, update, due_two, control, expiry)
        return h, t, near, due_three, due_four, last
    u = update.float().unflatten(-1, (expiry.size(0), -1))
    short, conditional, _ = gate_values(update, expiry)
    medium = (1-short)*conditional
    permanent = (1-short)*(1-conditional)
    # Normalize by the original force so reducing its permanent share attenuates the rotation.
    h, t = frame_transport.write((h, t), (permanent*u).flatten(-2), control,
                                 unscaled_power=update.float().square().mean(-1, keepdim=True))
    near = (due_two.float() + (short*u).flatten(-2)).to(update.dtype)
    last = (medium*u).flatten(-2).to(update.dtype)
    return h, t, near, due_three, due_four, last
