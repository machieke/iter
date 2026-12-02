"""Explicit posterior calibration and prior-relative candidate evidence."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .candidate import posterior_to_evidence
from .contracts import UNKNOWN, digest


@dataclass(frozen=True)
class CandidateCalibration:
    scorer_id: str
    dataset_hash: str
    fit: dict
    temperature: float
    unknown_prior: float
    known_threshold: float = 1.01
    unknown_threshold: float = 1.01
    feature_schema: str = "candidate-row-v1"

    def __post_init__(self):
        if (
            not self.scorer_id
            or not self.dataset_hash
            or self.feature_schema != "candidate-row-v1"
        ):
            raise ValueError(
                "Exact scorer and calibration data identities are required"
            )
        if (
            not 0 < self.unknown_prior < 1
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Invalid candidate prior or temperature")
        if not all(
            math.isfinite(x) and 0 <= x <= 1.01
            for x in (self.known_threshold, self.unknown_threshold)
        ):
            raise ValueError("Invalid selective thresholds")
        if (
            len(self.fit["mean"]) != 8
            or len(self.fit["scale"]) != 8
            or len(self.fit["weights"]) != 9
        ):
            raise ValueError("Candidate calibration feature dimensions differ")
        if (
            not all(
                math.isfinite(x)
                for k in ("mean", "scale", "weights")
                for x in self.fit[k]
            )
            or min(self.fit["scale"]) <= 0
        ):
            raise ValueError("Non-finite or degenerate calibration")

    @property
    def calibration_id(self):
        return "candidate-calibration:" + digest(asdict(self))

    def convert(self, scores):
        if len({s.concept_id for s in scores}) != len(scores):
            raise ValueError("Duplicate candidate scores")
        if any(s.scorer_id != self.scorer_id for s in scores):
            raise ValueError("Scorer does not match the calibration contract")
        if any(s.truncated or s.compatibility is None for s in scores):
            raise ValueError("Partial candidate sets cannot be silently calibrated")
        if not scores:
            return (
                {UNKNOWN: 1.0},
                {UNKNOWN: 1.0},
                dict(decision="unknown", reason="empty candidate set"),
            )
        ordered = sorted(scores, key=lambda s: (-s.compatibility, s.concept_id))
        raw = np.array([s.compatibility for s in ordered], float)
        x = np.array(
            [
                raw[0],
                raw[0] - raw[1] if len(raw) > 1 else 0,
                raw.std(),
                np.log1p(len(raw)),
                raw[:5].mean(),
                1.0,
                ordered[0].contradiction or 0.0,
                ordered[0].neutral or 0.0,
            ]
        )
        z = np.r_[1.0, (x - self.fit["mean"]) / self.fit["scale"]] @ self.fit["weights"]
        u = 1 / (1 + math.exp(-max(-30.0, min(30.0, float(z)))))
        p = np.exp((raw - raw.max()) / self.temperature)
        p = p / p.sum() * (1 - u)
        posterior = {s.concept_id: float(v) for s, v in zip(ordered, p)} | {UNKNOWN: u}
        prior = {
            s.concept_id: (1 - self.unknown_prior) / len(scores) for s in ordered
        } | {UNKNOWN: self.unknown_prior}
        likelihoods = posterior_to_evidence(posterior, prior)
        decision = (
            "unknown"
            if u >= self.unknown_threshold
            else "provisional" if p[0] >= self.known_threshold else "abstain"
        )
        return (
            posterior,
            likelihoods,
            dict(
                decision=decision,
                fitted_prior=prior,
                calibration_id=self.calibration_id,
                probability_is_truth=False,
            ),
        )
