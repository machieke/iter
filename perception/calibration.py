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

    def __post_init__(self):
        if self.version != 1 or not self.domain or not self.feature_names:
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

    @property
    def calibration_id(self):
        return "calibration:" + digest(record(self))

    def likelihoods(self, candidates):
        # A ratio potential relative to the configured prior; softmax lives in WorkingMemory.
        if any(
            not np.isfinite(value)
            for features in candidates.values()
            for value in features.values()
        ):
            raise ValueError("Calibration inputs must be finite")
        return {
            candidate: float(
                np.exp(
                    np.clip(
                        sum(
                            weight * features.get(name, 0.0)
                            for name, weight in zip(self.feature_names, self.weights)
                        ),
                        -30,
                        30,
                    )
                )
            )
            for candidate, features in candidates.items()
        }

    def supports(self, candidates, space_ids):
        if self.required_space_ids and set(space_ids) != set(self.required_space_ids):
            return False
        if self.candidate_policy == "alias-gated-v1":
            known = [
                features
                for candidate, features in candidates.items()
                if candidate != "__unknown__"
            ]
            return bool(known) and all(f.get("lexical") == 1 for f in known)
        return self.candidate_policy == "explicit-candidates"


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
        if "__unknown__" not in names or row["label"] not in names:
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
        arrays.append((x, names.index(row["label"]), np.log(prior)))
    for _ in range(iterations):
        gradient = regularization * weights
        for x, label, prior in arrays:
            logits = x @ weights + prior
            probabilities = np.exp(logits - max(logits))
            probabilities /= probabilities.sum()
            gradient += (probabilities @ x - x[label]) / len(arrays)
        weights -= learning_rate * gradient
    return Calibrator(
        list(feature_names), weights.tolist(), list(training_ids), ids, domain
    )
