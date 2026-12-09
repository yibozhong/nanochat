"""Training feedback through a damped least-squares inverse of the current vocabulary head."""
import torch


def inverse_feedback(grad, weight):
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    w = weight.to(dtype)
    gram = w.T @ w
    # Dividing by the mean eigenvalue sets the ridge relative to the current head scale.
    metric = gram / gram.diagonal().mean().clamp_min(1e-12)
    metric.diagonal().add_(0.125)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(metric))
    standard = grad.to(dtype)
    direction = standard @ inverse
    size = direction.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
    return (direction * (standard.norm(dim=-1, keepdim=True) / size)).to(grad.dtype)


def readout_input(hidden, weight):
    # Isolate the readout branch when another consumer shares the same hidden tensor.
    branch = hidden.view_as(hidden)
    fixed = weight.detach()
    branch.register_hook(lambda grad: inverse_feedback(grad, fixed))
    return branch
