"""Apply each recorded affine write in chronological and reversed order along depth."""
import math

import torch


def initial_state(embedding, groups):
    dtype = torch.float64 if embedding.dtype == torch.float64 else torch.float32
    product = torch.ones((*embedding.shape[:-1], groups, 1), dtype=dtype, device=embedding.device)
    return embedding, embedding, embedding, embedding, product


def compose(state, update, branch_input, controls, mode):
    _, _, _, _, product = state
    weights = controls.to(product.dtype)
    features = branch_input.unflatten(-1, (product.size(-2), -1)).to(product.dtype)
    def project(w):
        return (features*w[..., :-1]).sum(-1, keepdim=True)/math.sqrt(features.size(-1)) + w[..., -1:]
    scale = (.25*math.log(2)*project(weights[0]).tanh()).exp()
    reverse_fraction = project(weights[1]).sigmoid()
    return write(state, update, scale, reverse_fraction, mode)


def write(state, update, scale, reverse_fraction, mode):
    current, embedding, chronological, reversed_order, product = state
    if mode == 'plain':
        current = current + update
        return current, embedding, current, current, product
    def split(x):
        return x.unflatten(-1, (product.size(-2), -1)).to(product.dtype)
    forward = split(chronological)
    force = split(update)
    # Append the map to the outside of the old chronological composition.
    forward = forward + (scale-1)*(forward-split(embedding)) + force
    # In reverse order the new map is innermost. Its translation passes through
    # the linear part of every older map. All maps share the lexical origin.
    backward = split(reversed_order) + product*force
    forward = forward.flatten(-2).to(update.dtype)
    backward = backward.flatten(-2).to(update.dtype)
    if mode == 'chronological':
        current = forward
    elif mode == 'reversed':
        current = backward
    elif mode in ('both', 'equal'):
        weight = reverse_fraction if mode == 'both' else .5
        current = (split(forward) + weight*(split(backward)-split(forward))).flatten(-2).to(update.dtype)
    else:
        raise ValueError(f'Unknown affine composition order {mode}')
    return current, embedding, forward, backward, product*scale
