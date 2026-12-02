"""Opt-in stage selection using development risk reduction and measured costs."""

import math
from dataclasses import asdict, dataclass

from .contracts import digest


@dataclass(frozen=True)
class StageEstimate:
    risk_reduction: float
    seconds: float
    observations: int
    dataset_hash: str
    split: str = "development"

    def __post_init__(self):
        if (
            self.split != "development"
            or not self.dataset_hash
            or self.observations < 1
        ):
            raise ValueError("Anytime estimates require development provenance")
        if (
            not math.isfinite(self.risk_reduction)
            or not math.isfinite(self.seconds)
            or self.seconds <= 0
        ):
            raise ValueError("Invalid stage cost or gain")


class AnytimePolicy:
    def __init__(self, estimates, mode="adaptive", urgency=1.0, consequence=1.0):
        self.estimates = {
            k: v if isinstance(v, StageEstimate) else StageEstimate(**v)
            for k, v in estimates.items()
        }
        if mode not in {"fixed", "adaptive"} or not all(
            math.isfinite(x) and x > 0 for x in (urgency, consequence)
        ):
            raise ValueError("Invalid anytime policy constraints")
        self.mode, self.urgency, self.consequence = mode, urgency, consequence

    @property
    def policy_id(self):
        return "anytime:" + digest(
            [
                self.mode,
                self.urgency,
                self.consequence,
                {k: asdict(v) for k, v in self.estimates.items()},
            ]
        )

    def select(self, stages, seconds, operations):
        if any(s not in self.estimates for s in stages):
            raise ValueError("Missing development estimate for configured stage")
        remaining, selected = float(seconds) / self.urgency, []
        if self.mode == "fixed":
            ordered = list(stages)
        else:
            ordered = sorted(
                stages,
                key=lambda s: (
                    -max(0.0, self.estimates[s].risk_reduction)
                    * self.consequence
                    / self.estimates[s].seconds,
                    stages.index(s),
                ),
            )
        for stage in ordered:
            if len(selected) >= max(0, operations):
                break
            estimate = self.estimates[stage]
            if self.mode == "adaptive" and estimate.risk_reduction <= 0:
                continue
            if estimate.seconds <= remaining:
                selected.append(stage)
                remaining -= estimate.seconds
        # Execution preserves retrieval -> scoring -> reasoning dependencies.
        return [s for s in stages if s in selected]
