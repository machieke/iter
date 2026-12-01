"""Reproducible row-vector alignment. A map always includes its affine offset."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import digest, record


def matrix(value):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not result.size or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty finite matrix")
    return result


def normalize(value):
    value = np.asarray(value, dtype=np.float64)
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)


@dataclass
class Transformation:
    source_space_id: str
    target_space_id: str
    transformation_matrix: list
    source_center: list
    target_center: list
    scale: float
    training_dataset_hash: str
    method: str = "orthogonal"
    validation_metrics: dict = field(default_factory=dict)
    applicability_domain: str = "training distribution only"
    version: int = 1
    path: list = field(default_factory=list)

    def __post_init__(self):
        m = matrix(self.transformation_matrix)
        if (
            len(self.source_center) != m.shape[0]
            or len(self.target_center) != m.shape[1]
        ):
            raise ValueError("Transformation centers have incompatible dimensions")
        if (
            not np.isfinite(self.source_center).all()
            or not np.isfinite(self.target_center).all()
        ):
            raise ValueError("Invalid centers")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Scale must be finite and positive")
        if (
            not self.source_space_id
            or not self.target_space_id
            or not self.training_dataset_hash
        ):
            raise ValueError("Transformation requires spaces and training provenance")

    @property
    def transformation_id(self):
        return "transform:" + digest(record(self))

    @property
    def source_dimension(self):
        return len(self.transformation_matrix)

    @property
    def target_dimension(self):
        return len(self.target_center)

    def affine(self):
        a = np.asarray(self.transformation_matrix) * self.scale
        return a, np.asarray(self.target_center) - np.asarray(self.source_center) @ a

    def apply(self, vectors, source_space_id):
        if source_space_id != self.source_space_id:
            raise ValueError(
                "Source model/revision/layer/pooling/preprocessing mismatch"
            )
        vectors = np.asarray(vectors, dtype=np.float64)
        if (
            vectors.ndim not in (1, 2)
            or vectors.shape[-1] != self.source_dimension
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid source vectors")
        a, b = self.affine()
        return vectors @ a + b

    def then(self, other):
        if self.target_space_id != other.source_space_id:
            raise ValueError("Cannot compose incompatible spaces")
        a, b = self.affine()
        c, d = other.affine()
        return Transformation(
            self.source_space_id,
            other.target_space_id,
            (a @ c).tolist(),
            [0.0] * self.source_dimension,
            (b @ c + d).tolist(),
            1.0,
            digest([self.training_dataset_hash, other.training_dataset_hash]),
            "affine-composition",
            applicability_domain="intersection of component domains",
            path=(self.path or [self.transformation_id])
            + (other.path or [other.transformation_id]),
        )


def fit_alignment(
    x,
    y,
    source_space_id,
    target_space_id,
    dataset_hash=None,
    centered=False,
    scaling=False,
    proper_rotation=False,
    ridge=None,
):
    x, y = matrix(x), matrix(y)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Alignment requires at least two paired observations")
    if proper_rotation and x.shape[1] != y.shape[1]:
        raise ValueError("A determinant +1 rotation requires equal dimensions")
    sx = x.mean(axis=0) if centered else np.zeros(x.shape[1])
    sy = y.mean(axis=0) if centered else np.zeros(y.shape[1])
    a, b = x - sx, y - sy
    if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
        raise ValueError("Degenerate alignment corpus")
    if ridge is not None:
        if ridge <= 0 or proper_rotation or scaling:
            raise ValueError(
                "Ridge must be positive and cannot be constrained as a rotation"
            )
        r = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ b)
        method = "ridge:" + str(ridge)
    else:
        u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
        if proper_rotation and np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        r = u @ vt
        method = (
            ("proper-rotation" if proper_rotation else "orthogonal")
            if x.shape[1] == y.shape[1]
            else "rectangular-semi-orthogonal"
        )
    projected = a @ r
    scale = float(np.sum(projected * b) / np.sum(projected**2)) if scaling else 1.0
    if scale <= 0:
        raise ValueError("Global scale is not positive")
    result = Transformation(
        source_space_id,
        target_space_id,
        r.tolist(),
        sx.tolist(),
        sy.tolist(),
        scale,
        dataset_hash or digest([x.tolist(), y.tolist()]),
        method,
    )
    result.validation_metrics = {
        "training_rmse": float(
            np.sqrt(np.mean((result.apply(x, source_space_id) - y) ** 2))
        ),
        "training_samples": len(x),
        "source_rank": int(np.linalg.matrix_rank(a)),
        "target_rank": int(np.linalg.matrix_rank(b)),
        "rank_deficient": bool(np.linalg.matrix_rank(a) < x.shape[1]),
        "projection_loss": float(np.mean((a - projected @ np.linalg.pinv(r)) ** 2)),
    }
    return result


def fit_pca(x, source_space_id, dimension, dataset_hash=None):
    x = matrix(x)
    if not 1 <= dimension <= min(x.shape[0] - 1, x.shape[1]):
        raise ValueError("PCA dimension must fit the centered training rank")
    center = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - center, full_matrices=False)
    if np.sum(s**2) <= 1e-20:
        raise ValueError("PCA requires nonzero training variance")
    basis = vt[:dimension].T
    training_hash = dataset_hash or digest(x.tolist())
    target = "pca:" + digest([source_space_id, training_hash, dimension])
    return Transformation(
        source_space_id,
        target,
        basis.tolist(),
        center.tolist(),
        [0.0] * dimension,
        1.0,
        training_hash,
        "pca-projection",
        {
            "explained_variance_ratio": float(
                np.sum(s[:dimension] ** 2) / np.sum(s**2)
            ),
            "projection_loss": float(
                np.mean(((x - center) - (x - center) @ basis @ basis.T) ** 2)
            ),
        },
    )


def fit_cca(
    x,
    y,
    source_space_id,
    target_space_id,
    dimension,
    regularization=1e-3,
    dataset_hash=None,
):
    """Regularized CCA baseline with explicit, lossy maps to a shared canonical space."""
    x, y = matrix(x), matrix(y)
    if len(x) != len(y) or len(x) < 3 or regularization <= 0:
        raise ValueError("CCA requires paired observations and positive regularization")
    if not 1 <= dimension <= min(x.shape[1], y.shape[1], len(x) - 1):
        raise ValueError("Invalid CCA dimension")
    sx, sy = x.mean(axis=0), y.mean(axis=0)
    a, b = x - sx, y - sy

    def whiten(values):
        covariance = values.T @ values / (len(values) - 1) + regularization * np.eye(
            values.shape[1]
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        return (eigenvectors * (1 / np.sqrt(eigenvalues))) @ eigenvectors.T

    wx, wy = whiten(a), whiten(b)
    u, correlations, vt = np.linalg.svd(
        wx @ (a.T @ b / (len(x) - 1)) @ wy, full_matrices=False
    )
    training_hash = dataset_hash or digest([x.tolist(), y.tolist()])
    common = "cca:" + digest(
        [source_space_id, target_space_id, training_hash, dimension, regularization]
    )
    metrics = {
        "training_canonical_correlations": correlations[:dimension].tolist(),
        "regularization": regularization,
    }
    return (
        Transformation(
            source_space_id,
            common,
            (wx @ u[:, :dimension]).tolist(),
            sx.tolist(),
            [0.0] * dimension,
            1,
            training_hash,
            "cca-projection",
            dict(metrics),
        ),
        Transformation(
            target_space_id,
            common,
            (wy @ vt[:dimension].T).tolist(),
            sy.tolist(),
            [0.0] * dimension,
            1,
            training_hash,
            "cca-projection",
            dict(metrics),
        ),
    )


def retrieval_metrics(predicted, targets, k=5):
    predicted, targets = matrix(predicted), matrix(targets)
    if predicted.shape != targets.shape:
        raise ValueError("Evaluation requires paired vectors in the same space")
    similarities = normalize(predicted) @ normalize(targets).T
    order = np.argsort(-similarities, axis=1, kind="stable")
    ranks = np.argmax(order == np.arange(len(targets))[:, None], axis=1) + 1
    return {
        "mean_cosine": float(np.diag(similarities).mean()),
        "rmse": float(np.sqrt(np.mean((predicted - targets) ** 2))),
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_k": float(np.mean(ranks <= k)),
        "k": k,
        "mrr": float(np.mean(1.0 / ranks)),
        "samples": len(targets),
    }


def alignment_quality(predicted, targets, labels, expressions, k=5):
    """Semantic and neighborhood diagnostics in addition to exact paired retrieval."""
    predicted, targets = matrix(predicted), matrix(targets)
    if (
        predicted.shape != targets.shape
        or len(labels) != len(targets)
        or len(expressions) != len(targets)
    ):
        raise ValueError("Alignment labels and paired matrices must match")
    count = len(targets)
    if count < 2:
        raise ValueError("Need at least two held-out vectors")
    k = min(k, count - 1)
    a, b = normalize(predicted), normalize(targets)
    cross = a @ b.T
    best = np.argmax(cross, axis=1)
    left, right = a @ a.T, b @ b.T
    np.fill_diagonal(left, -np.inf)
    np.fill_diagonal(right, -np.inf)
    ln, rn = np.argsort(-left, axis=1)[:, :k], np.argsort(-right, axis=1)[:, :k]
    result = retrieval_metrics(predicted, targets, k)
    result.update(
        {
            "sense_recall_at_1": float(
                np.mean([labels[i] == labels[j] for i, j in enumerate(best)])
            ),
            "same_expression_wrong_sense_rate": float(
                np.mean(
                    [
                        expressions[i] == expressions[j] and labels[i] != labels[j]
                        for i, j in enumerate(best)
                    ]
                )
            ),
            "neighborhood_overlap_at_k": float(
                np.mean([len(set(x) & set(y)) / k for x, y in zip(ln, rn)])
            ),
            "largest_target_hub_fraction": float(
                np.bincount(best, minlength=count).max() / count
            ),
            "relative_reconstruction_error": float(
                np.linalg.norm(predicted - targets)
                / max(np.linalg.norm(targets), 1e-12)
            ),
        }
    )
    return result


def evaluate_transitivity(ab, bc, ac, ca, x, y, z):
    """All maps are supplied independently; provenance records how each was trained."""
    indirect = ab.then(bc)
    direct = ac.apply(x, ac.source_space_id)
    composed = indirect.apply(x, indirect.source_space_id)
    cycled = indirect.then(ca).apply(x, ab.source_space_id)
    return {
        "direct": retrieval_metrics(direct, z),
        "indirect": retrieval_metrics(composed, z),
        "ab": retrieval_metrics(ab.apply(x, ab.source_space_id), y),
        "composition_rmse": float(np.sqrt(np.mean((direct - composed) ** 2))),
        "cycle_rmse": float(np.sqrt(np.mean((cycled - x) ** 2))),
        "map_ids": [m.transformation_id for m in (ab, bc, ac, ca)],
        "independently_fit": all(not m.path for m in (ab, bc, ac, ca)),
        "caveat": "Cycle consistency alone does not establish semantic correctness.",
    }


class TransformationRegistry:
    """Content-addressed, append-only files; source vectors are never overwritten."""

    def __init__(self, path):
        self.path = Path(path)

    def register(self, transformation):
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / (
            transformation.transformation_id.split(":", 1)[1] + ".json"
        )
        payload = json.dumps(
            record(transformation), sort_keys=True, allow_nan=False, indent=2
        )
        # Publish only a complete file. Linking is atomic and refuses to replace an existing ID.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path, delete=False
        ) as file:
            temporary = file.name
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        try:
            try:
                os.link(temporary, target)
            except FileExistsError:
                if target.read_text(encoding="utf-8") != payload:
                    raise ValueError("Immutable registry collision")
        finally:
            os.unlink(temporary)
        return transformation.transformation_id

    def get(self, transformation_id):
        if not transformation_id.startswith("transform:"):
            raise ValueError("Invalid transformation identifier")
        key = transformation_id.split(":", 1)[1]
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid transformation identifier")
        result = Transformation(
            **json.loads((self.path / (key + ".json")).read_text(encoding="utf-8"))
        )
        if result.transformation_id != transformation_id:
            raise ValueError("Transformation integrity check failed")
        return result
