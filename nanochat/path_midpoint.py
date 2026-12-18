"""Evaluate the FFN once at the midpoint of the two normalized read vectors."""


def path_ffn(mlp, q0, q1):
    midpoint = ((q0.float() + q1.float()) * .5).to(q0.dtype)
    return mlp(midpoint)
