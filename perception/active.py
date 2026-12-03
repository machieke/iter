"""Typed, permission-aware local evidence acquisition; no external execution."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

ACTION_KINDS = {
    "widen",
    "concept-retrieval",
    "episodic-retrieval",
    "stronger-extractor",
    "clarification",
    "abstain",
}


@dataclass(frozen=True)
class EvidenceAction:
    identifier: str
    kind: str
    cost: float
    source: str
    permission: str
    outcomes: Tuple[Tuple[str, float, float], ...]
    failure_mode: str
    evidence_ids: frozenset = frozenset()

    def __post_init__(self):
        if (
            self.kind not in ACTION_KINDS
            or not self.identifier
            or not self.source
            or not self.failure_mode
        ):
            raise ValueError("Action identity, source and failure mode required")
        if self.permission not in {
            "local",
            "explicit",
            "unavailable",
            "oracle-simulation",
        }:
            raise ValueError("Unknown permission class")
        if not np.isfinite(self.cost) or self.cost < 0:
            raise ValueError("Nonnegative finite action cost required")
        if not self.outcomes or len({o[0] for o in self.outcomes}) != len(
            self.outcomes
        ):
            raise ValueError("Distinct observation outcomes required")
        if any(
            not np.isfinite(p) or not np.isfinite(loss) or p < 0 or not 0 <= loss <= 1
            for _, p, loss in self.outcomes
        ):
            raise ValueError("Invalid observation distribution")
        if abs(sum(p for _, p, _ in self.outcomes) - 1) > 1e-10:
            raise ValueError("Observation probabilities must sum to one")

    def expected_gain(self, current_loss, cost_weight=1.0):
        return (
            current_loss
            - sum(p * loss for _, p, loss in self.outcomes)
            - cost_weight * self.cost
        )


class ConditionalEvidencePolicy:
    """Choose declared conditional expected loss reduction; never invent outcomes."""

    def choose(
        self,
        actions,
        current_loss,
        remaining_budget,
        observed_ids=frozenset(),
        explicit_permissions=frozenset(),
        cost_weight=1.0,
    ):
        if not 0 <= current_loss <= 1 or remaining_budget < 0 or cost_weight < 0:
            raise ValueError("Invalid decision state")
        eligible = [
            a
            for a in actions
            if a.cost <= remaining_budget
            and not a.evidence_ids.intersection(observed_ids)
            and (
                a.permission == "local"
                or (a.permission == "explicit" and a.identifier in explicit_permissions)
            )
        ]
        if not eligible:
            return None
        best = min(
            eligible,
            key=lambda a: (
                -a.expected_gain(current_loss, cost_weight),
                a.cost,
                a.identifier,
            ),
        )
        return best if best.expected_gain(current_loss, cost_weight) > 0 else None


def fit_conditional_gain(features, gains, ridge=1.0):
    x, y = np.asarray(features, float), np.asarray(gains, float)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or len(x) < 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or ridge <= 0
    ):
        raise ValueError(
            "Finite development outcomes and positive regularization required"
        )
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 1e-8
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return dict(
        mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(), rows=len(x)
    )


def predict_conditional_gain(model, features):
    x = np.asarray(features, float)
    return np.column_stack(
        [np.ones(len(x)), (x - np.asarray(model["mean"])) / np.asarray(model["scale"])]
    ) @ np.asarray(model["weights"])
