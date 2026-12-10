"""Transport a per-token pair of feature vectors by a branch-generated rotation."""
import torch


def initial_frame(embedding):
    # A fixed quarter turn in each channel pair gives a second axis of equal length.
    even, odd = embedding.unflatten(-1, (-1, 2)).unbind(-1)
    return embedding, torch.stack((-odd, even), dim=-1).flatten(-2)


def read(frame, control):
    h, companion = frame
    angle = control[0]
    return (angle.cos()*h.float() + angle.sin()*companion.float()).to(h.dtype)


def write(frame, proposal, control, *, unscaled_power=None):
    """Apply the rank-two Cayley map without materializing a feature-space matrix."""
    h, companion = frame
    a, b, u = h.float(), companion.float(), proposal.float()
    angle = control[1]
    p = angle.cos()*a + angle.sin()*b
    # The analytic soft-normalization keeps the rotation differentiable at u=0.
    uu = u.square().mean(-1, keepdim=True)
    power = uu if unscaled_power is None else unscaled_power
    scale = control[2].sigmoid() * torch.rsqrt(.05**2 + power)
    pu = (p*u).mean(-1, keepdim=True)
    pp = p.square().mean(-1, keepdim=True)
    denom = 1 + scale.square()*(pp*uu - pu.square()).clamp_min(0)
    factor = 2*scale/denom

    def rotate(axis):
        px = (p*axis).mean(-1, keepdim=True)
        ux = (u*axis).mean(-1, keepdim=True)
        along_u = factor*(px + scale*(pu*px - pp*ux))
        along_p = factor*(-ux + scale*(pu*ux - uu*px))
        return (axis + along_u*u + along_p*p).to(h.dtype)

    return rotate(a), rotate(b)
