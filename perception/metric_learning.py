"""Bounded positive metrics and source-only adapters; opt-in research primitives."""

import numpy as np


def psd_factor(parameters, kind, width):
    """Torch factor B, M=B B^T, with finite, analytically bounded conditioning.

    Diagonal singular values lie in [exp(-2), exp(2)]. Low-rank
    additive norm is <=1. Full factor is I plus Frobenius-norm <.45
    perturbation, so its singular values remain in [.55,1.45].
    """
    import torch

    if kind == "identity":
        return torch.eye(width, dtype=torch.float64)
    if kind == "full":
        x = parameters[0]
        return torch.eye(width, dtype=x.dtype) + 0.45 * x / (
            1 + torch.linalg.vector_norm(x)
        )
    diagonal = torch.diag(torch.exp(2 * torch.tanh(parameters[0])))
    if kind == "diagonal":
        return diagonal
    if kind == "lowrank":
        x = parameters[1]
        return torch.cat((diagonal, x / (1 + torch.linalg.vector_norm(x))), dim=1)
    raise ValueError("Unsupported positive metric")


def canonical_metric_factor(factor, floor=1e-4, condition_cap=1e4):
    factor = np.asarray(factor, float)
    metric = factor @ factor.T
    eigenvalues = np.linalg.eigvalsh(metric)
    if (
        not np.isfinite(eigenvalues).all()
        or eigenvalues[0] < floor
        or eigenvalues[-1] / eigenvalues[0] > condition_cap
    ):
        raise ValueError(
            "Metric violates its preregistered positive/conditioning bounds"
        )
    return np.linalg.cholesky(metric), dict(
        eigenvalue_min=float(eigenvalues[0]),
        eigenvalue_max=float(eigenvalues[-1]),
        condition=float(eigenvalues[-1] / eigenvalues[0]),
        rank=int(np.sum(eigenvalues > eigenvalues[-1] * 1e-10)),
        floor=floor,
        condition_cap=condition_cap,
    )


def metric_cosine(x, y, factor):
    from .representations import unit

    return unit(np.asarray(x, float) @ factor) @ unit(np.asarray(y, float) @ factor).T
