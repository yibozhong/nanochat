"""Assign FFN neurons to one-read, four-read and permanent residual writes."""
import torch
from torch.nn import functional as F


def project_parts(features, weight):
    quarter = features.size(-1) // 4
    sizes = (quarter, quarter, 2*quarter)
    activations = features.split(sizes, dim=-1)
    weights = weight.to(features.dtype).split(sizes, dim=-1)
    return tuple(F.linear(x, w) for x, w in zip(activations, weights))


def write_parts(state, parts, merge=False):
    visible, due_now, due_two, due_three, due_four = state
    one, four, permanent = (part.float() for part in parts)
    total = one + four + permanent
    if merge:
        one = four = total * .25
    dtype = visible.dtype
    return ((visible.float() - due_now.float() + total).to(dtype),
            (due_two.float() + one).to(dtype), due_three, due_four, four.to(dtype))


def write_ffn(state, mlp, x, merge=False):
    return write_parts(state, project_parts(mlp.output_features(x), mlp.c_proj.weight), merge)


def compare_merged(model, data, microbatch):
    from nanochat.packed_training import evaluate
    original = model.compiled_steps
    model.compiled_steps = None
    try:
        separate, tokens = evaluate(model, data, microbatch=microbatch)
        for block in model.blocks:
            block.expiry_merge_ffn = True
        merged, matched = evaluate(model, data, microbatch=microbatch)
        assert tokens == matched
        return dict(separate_ce=separate, merged_ce=merged, tokens=tokens, merged_minus_separate=merged-separate)
    finally:
        for block in model.blocks:
            block.expiry_merge_ffn = False
        model.compiled_steps = original
