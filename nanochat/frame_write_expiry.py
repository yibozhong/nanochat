"""Keep permanent writes in an orthogonal frame and temporary writes in a depth queue."""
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


def write(state, update, control, expiry):
    h, t, _, due_two, due_three, due_four = state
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
