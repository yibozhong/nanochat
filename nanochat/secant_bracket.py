"""Use a sublayer's response at a trial point to settle the preceding residual step."""
import torch

GROUP_WIDTH = 8


def initial_state(x):
    slope = x.new_zeros((*x.shape[:-1], x.size(-1)//GROUP_WIDTH, 1), dtype=torch.float32)
    return x, x, torch.zeros_like(x), slope


def retract(anchor, step):
    """Restore the token's prior RMS, with an exact identity for a zero step."""
    adjusted = anchor + step
    axes = (-1, -2)
    scale = ((anchor.square().mean(axes, keepdim=True) + 1e-12)
             / (adjusted.square().mean(axes, keepdim=True) + 1e-12)).sqrt()
    return adjusted * scale


def gate(probe, controls):
    return (probe*controls[..., :-1]).sum(-1, keepdim=True)*GROUP_WIDTH**-0.5 + controls[..., -1:]


def reference_advance(state, force, proposal, review):
    _, anchor, pending, start_slope = state
    h = anchor.float().unflatten(-1, (-1, GROUP_WIDTH))
    v = pending.float().unflatten(-1, (-1, GROUP_WIDTH))
    f = force.float().unflatten(-1, (-1, GROUP_WIDTH))
    probe = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 0.0025)
    if review is None:
        settled, free = h, probe
    else:
        reverse = (-(v*probe).mean(-1, keepdim=True)).relu()
        calibration = 4*gate(probe, review).sigmoid()
        retained = (start_slope + 1e-6) / (start_slope + 1e-6 + calibration*reverse)
        settled = retract(h, retained*v)
        # A negative component settled the old bracket; only the remainder
        # initiates a new step. The floor is active only for tiny proposals.
        free = probe + v*(reverse/v.square().mean(-1, keepdim=True).clamp_min(1e-8))
    step_size = 0.5*gate(probe, proposal).sigmoid()
    new_pending = (step_size*free).to(force.dtype)
    new_anchor = settled.to(anchor.dtype)
    new_slope = (free*new_pending.float()).mean(-1, keepdim=True)
    trial = retract(new_anchor.float(), new_pending.float()).to(force.dtype)
    return trial.flatten(-2), new_anchor.flatten(-2), new_pending.flatten(-2), new_slope


def advance(state, force, proposal, review):
    from nanochat.secant_fused import SecantUpdate
    return SecantUpdate.apply(state[1], state[2], state[3], force, proposal, review)
