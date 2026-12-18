"""Trapezoidal FFN average on the normalized attention segment."""


def path_ffn(mlp, q0, q1):
    # The shared bias-free output projection is linear, so apply it once.
    a = mlp.c_fc(q0).float().relu().square()
    b = mlp.c_fc(q1).float().relu().square()
    return mlp.c_proj(((a+b)*.5).to(q0.dtype))
