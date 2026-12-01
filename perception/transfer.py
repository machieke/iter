"""Experimental full-width fitting and single-source concept transfer.

No runtime defaults import or enable this module. Covariances are accumulated in
float64 batches; token vectors and transformed copies remain separate objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .alignment import Transformation, matrix, normalize
from .contracts import UNKNOWN, digest


@dataclass
class PairedMoments:
    n: int = 0
    mean_x: object = None
    mean_y: object = None
    xx: object = None
    yy: object = None
    xy: object = None

    def update(self, x, y):
        x, y = matrix(x), matrix(y)
        if len(x) != len(y):
            raise ValueError("Unpaired batches")
        mx, my = x.mean(0), y.mean(0)
        a, b = x - mx, y - my
        if not self.n:
            self.n, self.mean_x, self.mean_y = len(x), mx, my
            self.xx, self.yy, self.xy = a.T @ a, b.T @ b, a.T @ b
            return self
        if x.shape[1] != len(self.mean_x) or y.shape[1] != len(self.mean_y):
            raise ValueError("Batch dimensions changed")
        dx, dy = mx - self.mean_x, my - self.mean_y
        total, factor = self.n + len(x), self.n * len(x) / (self.n + len(x))
        self.xx += a.T @ a + factor * np.outer(dx, dx)
        self.yy += b.T @ b + factor * np.outer(dy, dy)
        self.xy += a.T @ b + factor * np.outer(dx, dy)
        self.mean_x += dx * len(x) / total
        self.mean_y += dy * len(x) / total
        self.n = total
        return self

    @classmethod
    def from_arrays(cls, x, y, batch_size=512):
        if len(x) != len(y) or len(x) < 2 or batch_size < 1:
            raise ValueError(
                "At least two paired rows and positive batch size required"
            )
        result = cls()
        for start in range(0, len(x), batch_size):
            result.update(x[start : start + batch_size], y[start : start + batch_size])
        return result


def spectrum_diagnostics(values, n, width):
    values = np.maximum(np.asarray(values, dtype=float), 0)
    total = values.sum()
    if not total:
        return {
            "rank": 0,
            "effective_rank": 0.0,
            "condition": None,
            "spectrum": values.tolist(),
        }
    tolerance = max(n, width) * np.finfo(float).eps * values.max()
    rank = int(np.count_nonzero(values > tolerance))
    p = values[values > 0] / total
    return {
        "rank": rank,
        "effective_rank": float(np.exp(-np.sum(p * np.log(p)))),
        "condition": float(values.max() / values.min()) if rank == width else None,
        "tolerance": float(tolerance),
        "spectrum": values.tolist(),
    }


def fit_moments(
    stats, centered=True, proper=False, scaling="none", ridge=None, diagnostics=True
):
    if stats.n < 2:
        raise ValueError("Insufficient pairs")
    d, e = stats.xy.shape
    if proper and d != e:
        raise ValueError("Proper rotation requires equal native width")
    if ridge is not None and (ridge <= 0 or proper or scaling != "none"):
        raise ValueError("Invalid ridge constraints")
    if scaling not in {"none", "norm", "least-squares"}:
        raise ValueError("Unknown scaling rule")
    xx, yy, xy = stats.xx.copy(), stats.yy.copy(), stats.xy.copy()
    sx, sy = stats.mean_x.copy(), stats.mean_y.copy()
    if not centered:
        xx += stats.n * np.outer(sx, sx)
        yy += stats.n * np.outer(sy, sy)
        xy += stats.n * np.outer(sx, sy)
        sx, sy = np.zeros(d), np.zeros(e)
    if min(np.trace(xx), np.trace(yy)) <= 1e-15:
        raise ValueError("Degenerate alignment corpus")
    u, s, vt = np.linalg.svd(xy, full_matrices=False)
    if ridge is None:
        r = u @ vt
        if proper and np.linalg.slogdet(r)[0] < 0:
            u[:, -1] *= -1
            r = u @ vt
    else:
        r = np.linalg.solve(xx + ridge * np.eye(d), xy)
    projected_energy = float(np.sum(r * (xx @ r)))
    scale = 1.0
    if scaling == "norm":
        scale = float(np.sqrt(np.trace(yy) / np.trace(xx)))
    if scaling == "least-squares":
        scale = float(np.sum(r * xy) / projected_energy)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Invalid positive scale")
    a = r * scale
    b = sy - sx @ a
    residual = max(
        0.0,
        float(
            scale * scale * projected_energy + np.trace(yy) - 2 * scale * np.sum(r * xy)
        ),
    )
    info = {
        "training_samples": stats.n,
        "source_width": d,
        "target_width": e,
        "centered": centered,
        "proper_rotation": proper,
        "scaling": scaling,
        "scale": scale,
        "ridge": ridge,
        "optimization_objective": "regularized least squares"
        if ridge is not None
        else "maximum cross-covariance trace with column orthogonality; not general least-squares optimality for anisotropic wide sources"
        if d > e
        else "orthogonal least squares (unscaled factor)",
        "training_rmse": float(np.sqrt(residual / (stats.n * e))),
        "norm_preservation": "not constrained by ridge"
        if ridge is not None
        else "both"
        if d == e
        else "source"
        if d < e
        else "target; source loses null-space components",
        "norm_preservation_scope": "unscaled orthogonal factor on centered differences; affine translation and positive scale are separate"
        if ridge is None
        else "unconstrained linear ridge map",
        "orthogonality_error": float(
            np.linalg.norm((r.T @ r - np.eye(e)) if d >= e else (r @ r.T - np.eye(d)))
        )
        if ridge is None
        else None,
        "determinant": float(np.linalg.slogdet(r)[0] * np.exp(np.linalg.slogdet(r)[1]))
        if d == e and ridge is None
        else None,
    }
    if diagnostics:
        # Covariance eigenvalues can incur roundoff near zero. Report covariance
        # ranks directly with a tolerance on covariance scale, not sqrt noise.
        ex = np.maximum(np.linalg.eigvalsh(xx)[::-1], 0)
        ey = np.maximum(np.linalg.eigvalsh(yy)[::-1], 0)
        info.update(
            source_covariance=spectrum_diagnostics(ex, stats.n, d),
            target_covariance=spectrum_diagnostics(ey, stats.n, e),
            cross_covariance=spectrum_diagnostics(s, stats.n, min(d, e)),
        )
        info["rank_deficient"] = any(
            info[k]["rank"] < w
            for k, w in [
                ("source_covariance", d),
                ("target_covariance", e),
                ("cross_covariance", min(d, e)),
            ]
        )
        info["uniquely_identified"] = bool(
            not info["rank_deficient"] and d == e and ridge is None
        )
    return a, b, info


def pca_basis(x, dimension=None):
    stats = PairedMoments.from_arrays(x, x)
    values, vectors = np.linalg.eigh(stats.xx)
    order = np.argsort(-values, kind="stable")
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    # Fix eigenvector sign for deterministic cache identity.
    pivots = np.argmax(abs(vectors), axis=0)
    vectors *= np.where(vectors[pivots, np.arange(len(pivots))] < 0, -1.0, 1.0)
    dimension = dimension or x.shape[1]
    if not 1 <= dimension <= min(len(x) - 1, x.shape[1]):
        raise ValueError("Invalid PCA dimension")
    return stats.mean_x, vectors[:, :dimension], values


def affine_transformation(a, b, source, target, training_hash, method, metrics=None):
    return Transformation(
        source,
        target,
        np.asarray(a).tolist(),
        [0.0] * len(a),
        np.asarray(b).tolist(),
        1.0,
        training_hash,
        method,
        validation_metrics=metrics or {},
    )


@dataclass
class TransferMemory:
    """Target-native prototypes with no target query encoder or callback.

    `query` accepts exactly one pre-existing source embedding. It neither
    re-encodes with the target nor declares the transformed view new evidence.
    """

    target_space_id: str
    concept_ids: list
    prototypes: object
    inventory_hash: str

    def __post_init__(self):
        self.prototypes = matrix(self.prototypes).copy()
        if len(self.concept_ids) != len(self.prototypes) or len(
            set(self.concept_ids)
        ) != len(self.concept_ids):
            raise ValueError("Invalid concept inventory")
        if not self.target_space_id or not self.inventory_hash:
            raise ValueError("Inventory requires exact space and provenance")

    def query(self, embedding, transformation):
        if transformation.target_space_id != self.target_space_id:
            raise ValueError("Target space mismatch")
        vector = transformation.apply(embedding.vector, embedding.space.space_id)
        if len(vector) != self.prototypes.shape[1]:
            raise ValueError("Inventory width mismatch")
        scores = normalize(vector) @ normalize(self.prototypes).T
        return {
            "scores": dict(zip(self.concept_ids, map(float, scores))),
            "unknown_candidate": UNKNOWN,
            "transformed_vector": vector.tolist(),
            "source_embedding_id": embedding.embedding_id,
            "observation_ids": list(embedding.provenance.get("observation_ids", [])),
            "transformation_id": transformation.transformation_id,
            "inventory_hash": self.inventory_hash,
            "independent_evidence": False,
            "query_encoder_passes": 0,
        }


@dataclass
class TransformationGraph:
    edges: dict = field(default_factory=dict)
    validations: dict = field(default_factory=dict)

    def add(self, transformation, domain, reliability, uncertainty, cost):
        if not 0 <= reliability <= 1 or not np.isfinite(cost) or cost < 0 or not domain:
            raise ValueError("Invalid edge metadata")
        key = (transformation.source_space_id, transformation.target_space_id)
        if key[0] == key[1]:
            raise ValueError("Graph edges must change spaces")
        self.edges[key] = {
            "transform": transformation,
            "domain": domain,
            "reliability": reliability,
            "uncertainty": uncertainty,
            "cost": cost,
            "transform_id": transformation.transformation_id,
        }

    def paths(self, source, target, max_hops=2):
        if max_hops < 1:
            raise ValueError("Positive hop limit required")
        result = []

        def walk(nodes):
            if nodes[-1] == target:
                result.append(tuple(nodes))
                return
            if len(nodes) - 1 == max_hops:
                return
            for a, b in sorted(self.edges):
                if a == nodes[-1] and b not in nodes:
                    walk(nodes + [b])

        walk([source])
        return result

    def validate_path(self, path, score, domain, development_hash, uncertainty=None):
        if len(path) < 2 or len(set(path)) != len(path) or not 0 <= score <= 1:
            raise ValueError("Invalid simple path validation")
        for edge in zip(path, path[1:]):
            if edge not in self.edges or self.edges[edge]["domain"] != domain:
                raise ValueError("Path/domain mismatch")
        if not development_hash:
            raise ValueError("Development provenance required")
        self.validations[(tuple(path), domain)] = {
            "score": score,
            "development_hash": development_hash,
            "uncertainty": uncertainty,
            "transform_ids": [
                self.edges[e]["transform_id"] for e in zip(path, path[1:])
            ],
        }

    def select(self, source, target, domain, max_hops=2):
        choices = []
        for path in self.paths(source, target, max_hops):
            validation = self.validations.get((path, domain))
            ids = [self.edges[e]["transform_id"] for e in zip(path, path[1:])]
            if validation and validation["transform_ids"] == ids:
                choices.append((-validation["score"], len(path), path))
        if not choices:
            raise ValueError("No complete path validation for this domain")
        return min(choices)[2]

    def compose(self, path):
        if len(path) < 2 or len(set(path)) != len(path):
            raise ValueError("Expected a simple path")
        result = self.edges[(path[0], path[1])]["transform"]
        for a, b in zip(path[1:], path[2:]):
            result = result.then(self.edges[(a, b)]["transform"])
        return result

    @property
    def graph_id(self):
        return "graph:" + digest(
            {
                "edges": [
                    {k: v for k, v in e.items() if k != "transform"}
                    for _, e in sorted(self.edges.items())
                ],
                "validations": [
                    [list(p), d, v] for (p, d), v in sorted(self.validations.items())
                ],
            }
        )
