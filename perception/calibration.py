"""Held-out log-linear calibration. A missing calibration artifact means abstention."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contracts import digest, record


@dataclass
class Calibrator:
    feature_names: list
    weights: list
    training_ids: list
    calibration_ids: list
    domain: str
    version: int = 1
    required_space_ids: list = field(default_factory=list)
    candidate_policy: str = "explicit-candidates"
    feature_means: list = field(default_factory=list)
    feature_scales: list = field(default_factory=list)
    feature_schema: str = "legacy-v1"
    required_transformation_ids: list = field(default_factory=list)
    unknown_prior: float = 0.2
    fit_metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.version not in {1, 2} or not self.domain or not self.feature_names:
            raise ValueError("Invalid calibration schema or domain")
        if len(set(self.feature_names)) != len(self.feature_names) or len(
            self.weights
        ) != len(self.feature_names):
            raise ValueError("Calibration feature names and weights must match")
        if not np.isfinite(self.weights).all():
            raise ValueError("Calibration weights must be finite")
        if (
            set(self.training_ids) & set(self.calibration_ids)
            or not self.calibration_ids
        ):
            raise ValueError("Calibration and training observations must be separate")
        if self.candidate_policy not in {"explicit-candidates", "alias-gated-v1"}:
            raise ValueError("Unknown candidate policy")
        if not 0 < self.unknown_prior < 1:
            raise ValueError("Invalid calibrated prior")
        if self.feature_schema not in {"legacy-v1", "relative-v1"}:
            raise ValueError("Unknown calibration feature schema")
        if self.version == 1 and (
            self.feature_means
            or self.feature_scales
            or self.feature_schema != "legacy-v1"
            or self.required_transformation_ids
            or self.unknown_prior != 0.2
            or self.fit_metadata
        ):
            raise ValueError("New calibration metadata requires version 2")
        if self.version == 2:
            if len(self.feature_means) != len(self.weights) or len(
                self.feature_scales
            ) != len(self.weights):
                raise ValueError("Calibration preprocessing shape mismatch")
            if (
                not np.isfinite(self.feature_means).all()
                or not np.isfinite(self.feature_scales).all()
                or min(self.feature_scales) <= 0
            ):
                raise ValueError("Invalid calibration preprocessing")

    @property
    def calibration_id(self):
        payload = record(self)
        if self.version == 1:
            # Preserve the identities of artifacts and evidence produced in cycle 1.
            for key in (
                "feature_means",
                "feature_scales",
                "feature_schema",
                "required_transformation_ids",
                "unknown_prior",
                "fit_metadata",
            ):
                payload.pop(key)
        return "calibration:" + digest(payload)

    def likelihoods(self, candidates):
        # A ratio potential relative to the configured prior; softmax lives in WorkingMemory.
        if any(
            not np.isfinite(value)
            for features in candidates.values()
            for value in features.values()
        ):
            raise ValueError("Calibration inputs must be finite")
        means = self.feature_means or [0.0] * len(self.weights)
        scales = self.feature_scales or [1.0] * len(self.weights)
        return {
            candidate: float(
                np.exp(
                    np.clip(
                        sum(
                            weight * (features.get(name, 0.0) - mean) / scale
                            for name, weight, mean, scale in zip(
                                self.feature_names, self.weights, means, scales
                            )
                        ),
                        -30,
                        30,
                    )
                )
            )
            for candidate, features in candidates.items()
        }

    def supports(self, candidates, space_ids, transformation_ids=()):
        if self.required_space_ids and set(space_ids) != set(self.required_space_ids):
            return False
        if self.version == 2 and set(transformation_ids) != set(
            self.required_transformation_ids
        ):
            return False
        if self.candidate_policy == "alias-gated-v1":
            known = [
                features
                for candidate, features in candidates.items()
                if candidate != "__unknown__"
            ]
            return bool(known) and all(f.get("lexical") == 1 for f in known)
        return self.candidate_policy == "explicit-candidates"


RELATIVE_FEATURES = [
    "known_bias",
    "relative_score",
    "margin",
    "agreement",
    "score_spread",
    "unknown",
    "unknown_max_score",
    "unknown_margin",
    "unknown_disagreement",
]


def relative_features(candidates):
    """Derived only from retrieved scores. No stage, source labels or gold concepts."""
    known = sorted(c for c in candidates if c != "__unknown__")
    if not known:
        return {"__unknown__": {"unknown": 1.0}}
    # Native-space keys give per-model disagreement; a fused score alone is a one-view input.
    spaces = sorted(
        set.intersection(*(set(candidates[c]) for c in known))
        - {"lexical", "score", "unknown"}
    )
    spaces = [key for key in spaces if key.startswith(("space:", "view:"))]
    scores = (
        np.array([[candidates[c].get(key, 0.0) for c in known] for key in spaces])
        if spaces
        else np.array([[candidates[c].get("score", 0.0) for c in known]])
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite retrieval features")
    average = scores.mean(axis=0)
    top = scores.max(axis=1, keepdims=True)
    ties = np.isclose(scores, top, rtol=0, atol=1e-12)
    votes = (ties / ties.sum(axis=1, keepdims=True)).mean(axis=0)
    ordered = np.sort(average)
    gap = float(ordered[-1] - ordered[-2]) if len(known) > 1 else 0.0
    result = {}
    for i, candidate in enumerate(known):
        result[candidate] = dict(
            candidates[candidate],
            known_bias=1.0,
            relative_score=float(average[i] - average.mean()),
            margin=float(average[i] - max(np.delete(average, i)))
            if len(known) > 1
            else 0.0,
            agreement=float(votes[i]),
            score_spread=float(scores[:, i].std()),
        )
    result["__unknown__"] = {
        "lexical": 0.0,
        "unknown": 1.0,
        "unknown_max_score": float(average.max()),
        "unknown_margin": gap,
        "unknown_disagreement": float(1 - votes.max()),
    }
    return result


def target_distribution(row, names):
    if "target" in row:
        if not set(row["target"]) <= set(names):
            raise ValueError("Target contains a concept outside the candidates")
        target = np.array([row["target"].get(name, 0.0) for name in names], dtype=float)
    else:
        if row["label"] not in names:
            raise ValueError("Target is outside the candidates")
        target = np.array([float(name == row["label"]) for name in names])
    if (
        not np.isfinite(target).all()
        or np.any(target < 0)
        or not np.isclose(target.sum(), 1)
    ):
        raise ValueError("Target must be a probability distribution")
    return target


def fit_regularized_calibrator(
    examples,
    feature_names,
    training_ids=(),
    domain="unspecified",
    regularization=0.1,
    unknown_prior=0.2,
    standardize=True,
    feature_schema="legacy-v1",
    max_iterations=100,
    tolerance=1e-8,
):
    """Damped Newton optimization; preprocessing fitted exclusively on calibration rows.

    Supports soft targets for ambiguous known alternatives. Unknown is a separate
    semantic alternative, not a synonym for abstention. Per-row weights may balance
    dependent sequences; evaluation/grouping remains the caller's responsibility.
    """
    ids = [row["id"] for row in examples]
    if not ids or len(ids) != len(set(ids)) or set(ids) & set(training_ids):
        raise ValueError(
            "Calibration observations must be unique and separate from training"
        )
    if (
        regularization <= 0
        or not 0 < unknown_prior < 1
        or not feature_names
        or max_iterations < 1
    ):
        raise ValueError("Invalid calibration parameters")
    arrays = []
    for row in examples:
        names = list(row["candidates"])
        if "__unknown__" not in names:
            raise ValueError("Missing unknown hypothesis")
        x = np.asarray(
            [
                [row["candidates"][name].get(f, 0.0) for f in feature_names]
                for name in names
            ],
            dtype=float,
        )
        if not np.isfinite(x).all():
            raise ValueError("Calibration inputs must be finite")
        prior = (
            np.array(
                [
                    unknown_prior
                    if name == "__unknown__"
                    else (1 - unknown_prior) / (len(names) - 1)
                    for name in names
                ]
            )
            if len(names) > 1
            else np.ones(1)
        )
        weight = float(row.get("weight", 1.0))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Calibration row weights must be positive")
        arrays.append((x, target_distribution(row, names), np.log(prior), weight))
    all_x = np.concatenate([x for x, _, _, _ in arrays])
    means = all_x.mean(axis=0) if standardize else np.zeros(len(feature_names))
    scales = all_x.std(axis=0) if standardize else np.ones(len(feature_names))
    scales = np.where(scales > 1e-10, scales, 1.0)
    arrays = [
        ((x - means) / scales, target, prior, weight)
        for x, target, prior, weight in arrays
    ]
    total_weight = sum(weight for _, _, _, weight in arrays)

    def objective(weights, derivatives=False):
        loss = regularization * float(weights @ weights) / 2
        gradient = regularization * weights.copy()
        hessian = regularization * np.eye(len(weights))
        for x, target, prior, weight in arrays:
            logits = x @ weights + prior
            shifted = logits - logits.max()
            normalizer = np.log(np.exp(shifted).sum())
            probability = np.exp(shifted - normalizer)
            fraction = weight / total_weight
            loss -= fraction * float(target @ (shifted - normalizer))
            if derivatives:
                gradient += fraction * x.T @ (probability - target)
                hessian += (
                    fraction
                    * x.T
                    @ (np.diag(probability) - np.outer(probability, probability))
                    @ x
                )
        return loss, gradient, hessian

    weights = np.zeros(len(feature_names))
    converged = False
    for iteration in range(max_iterations):
        loss, gradient, hessian = objective(weights, True)
        if np.max(np.abs(gradient)) <= tolerance:
            converged = True
            break
        direction = np.linalg.solve(hessian, gradient)
        step = 1.0
        while step > 1e-10:
            candidate = weights - step * direction
            if objective(candidate)[0] <= loss - 1e-4 * step * float(
                gradient @ direction
            ):
                weights = candidate
                break
            step *= 0.5
        else:
            break
    loss, gradient, _ = objective(weights, True)
    converged = converged or np.max(np.abs(gradient)) <= tolerance
    return Calibrator(
        list(feature_names),
        weights.tolist(),
        list(training_ids),
        ids,
        domain,
        version=2,
        feature_means=means.tolist(),
        feature_scales=scales.tolist(),
        feature_schema=feature_schema,
        unknown_prior=unknown_prior,
        fit_metadata={
            "solver": "damped-newton",
            "regularization": regularization,
            "standardized": standardize,
            "iterations": iteration + 1,
            "converged": bool(converged),
            "objective": float(loss),
            "gradient_max": float(np.max(np.abs(gradient))),
        },
    )


def fit_calibrator(
    examples,
    feature_names,
    training_ids=(),
    domain="unspecified",
    iterations=500,
    learning_rate=0.1,
    regularization=0.01,
    unknown_prior=0.2,
):
    """Fit only on calibration examples: {id, candidates:{concept:features}, label}."""
    ids = [row["id"] for row in examples]
    if not ids or len(ids) != len(set(ids)) or set(ids) & set(training_ids):
        raise ValueError(
            "Calibration observations must be unique and separate from training"
        )
    if not 0 < unknown_prior < 1:
        raise ValueError("Invalid unknown prior")
    weights = np.zeros(len(feature_names))
    arrays = []
    for row in examples:
        names = list(row["candidates"])
        if "__unknown__" not in names:
            raise ValueError("Calibration requires unknown and the target hypothesis")
        x = np.asarray(
            [
                [row["candidates"][name].get(f, 0.0) for f in feature_names]
                for name in names
            ]
        )
        prior = (
            np.array(
                [
                    unknown_prior
                    if n == "__unknown__"
                    else (1 - unknown_prior) / (len(names) - 1)
                    for n in names
                ]
            )
            if len(names) > 1
            else np.ones(1)
        )
        arrays.append((x, target_distribution(row, names), np.log(prior)))
    for _ in range(iterations):
        gradient = regularization * weights
        for x, target, prior in arrays:
            logits = x @ weights + prior
            probabilities = np.exp(logits - max(logits))
            probabilities /= probabilities.sum()
            gradient += ((probabilities - target) @ x) / len(arrays)
        weights -= learning_rate * gradient
    kwargs = (
        {}
        if unknown_prior == 0.2
        else {
            "version": 2,
            "feature_means": [0.0] * len(weights),
            "feature_scales": [1.0] * len(weights),
            "unknown_prior": unknown_prior,
        }
    )
    return Calibrator(
        list(feature_names), weights.tolist(), list(training_ids), ids, domain, **kwargs
    )
