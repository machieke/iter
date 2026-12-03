"""Frozen-vector spectral operators; experimental, with no default integration."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Spectrum:
    mean: np.ndarray
    values: np.ndarray
    basis: np.ndarray
    count: int

    @classmethod
    def fit(cls, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("Finite matrix with at least two training rows required")
        mean = x.mean(axis=0)
        centered = x - mean
        values, basis = np.linalg.eigh(centered.T @ centered / (len(x) - 1))
        order = np.argsort(-values, kind="stable")
        return cls(
            mean, np.maximum(values[order], 0), canonical_signs(basis[:, order]), len(x)
        )

    def operator(self, alpha=0.0, epsilon=1e-4, width=None, shrinkage=0.0):
        if not 0 <= alpha <= 1 or epsilon <= 0 or not 0 <= shrinkage <= 1:
            raise ValueError("Invalid tempering, floor or shrinkage")
        width = len(self.values) if width is None else width
        if not 1 <= width <= len(self.values):
            raise ValueError("Invalid width")
        scale = max(float(self.values.mean()), np.finfo(float).tiny)
        values = (1 - shrinkage) * self.values[:width] + shrinkage * scale
        gains = np.power(values + epsilon * scale, -alpha / 2)
        # Full-width alpha=0 is exactly the identity, not an arbitrary basis.
        if width == len(self.values):
            return (self.basis * gains) @ self.basis.T if alpha else np.eye(width)
        return self.basis[:, :width] * gains

    def diagnostics(self):
        total = self.values.sum()
        p = self.values / total if total else np.zeros_like(self.values)
        positive = p > 0
        largest = float(self.values[0])
        smallest = float(self.values[-1])
        return dict(
            count=self.count,
            width=len(self.values),
            eigenvalues=self.values.tolist(),
            numerical_ranks={
                str(t): int(np.sum(self.values > largest * t))
                for t in (1e-6, 1e-8, 1e-10)
            },
            effective_rank=(
                float(np.exp(-np.sum(p[positive] * np.log(p[positive]))))
                if total
                else 0.0
            ),
            participation_ratio=float(1 / np.sum(p * p)) if total else 0.0,
            condition=largest / smallest if smallest > 0 else None,
            leading_variance_fraction=float(p[0]),
        )


def canonical_signs(basis):
    """Deterministic signs; repeated eigenvalues still identify subspaces only."""
    basis = np.asarray(basis, float).copy()
    pivots = np.argmax(abs(basis), axis=0)
    signs = np.sign(basis[pivots, np.arange(basis.shape[1])])
    return basis * np.where(signs == 0, 1, signs)


def procrustes(x, y):
    """Row-vector rectangular semi-orthogonal map; not generally invertible."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Aligned finite pairs required")
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vt


def conditioned_map(
    x,
    y,
    source_spectrum,
    target_spectrum,
    alpha_source=0.0,
    alpha_target=0.0,
    epsilon=1e-4,
):
    a = source_spectrum.operator(alpha_source, epsilon)
    b = target_spectrum.operator(alpha_target, epsilon)
    xc, yc = (
        np.asarray(x, float) - source_spectrum.mean,
        np.asarray(y, float) - target_spectrum.mean,
    )
    rotation = procrustes(xc @ a, yc @ b)
    conditioned = a @ rotation
    native = np.linalg.solve(b.T, conditioned.T).T
    return dict(
        linear=native,
        offset=target_spectrum.mean - source_spectrum.mean @ native,
        conditioned=conditioned,
        target_operator=b,
        rotation=rotation,
    )


def compose(first, second):
    a, b = first
    c, d = second
    return a @ c, b @ c + d


def householder(vectors, width=None):
    vectors = np.asarray(vectors, float)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Finite reflection vectors required")
    width = vectors.shape[1] if width is None else width
    if vectors.shape[1] != width:
        raise ValueError("Reflection width mismatch")
    result = np.eye(width)
    for v in vectors:
        norm = v @ v
        if norm <= np.finfo(float).tiny:
            raise ValueError("Zero reflection vector")
        result -= 2 * np.outer(result @ v, v) / norm
    return result


def ordered_psd_basis(factor, previous=None, tolerance=1e-10):
    """Bounded SpecMRL-inspired Gram basis, with repeated-subspace alignment."""
    factor = np.asarray(factor, float)
    if factor.ndim != 2 or not np.isfinite(factor).all():
        raise ValueError("Finite factor required")
    values, basis = np.linalg.eigh(factor @ factor.T)
    values, basis = values[::-1], basis[:, ::-1]
    if previous is not None:
        previous = np.asarray(previous, float)
        if previous.shape != basis.shape:
            raise ValueError("Previous basis shape mismatch")
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and abs(
                values[end] - values[start]
            ) <= tolerance * max(1.0, abs(values[0])):
                end += 1
            basis[:, start:end] = basis[:, start:end] @ procrustes(
                basis[:, start:end], previous[:, start:end]
            )
            start = end
    return np.maximum(values, 0), canonical_signs(basis)
