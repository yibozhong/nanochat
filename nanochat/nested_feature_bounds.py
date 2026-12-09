"""Refine each token's feasible feature interval across depth."""

INITIAL_RADIUS = 4.0


def refine(center, radius, update):
    fraction = (update.to(center.dtype) / INITIAL_RADIUS).tanh()
    return center + radius * fraction, radius * (1.0 - fraction.abs())
