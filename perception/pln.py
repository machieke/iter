"""Explicit PLN boundary; truth strength is not implicitly a concept posterior."""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
from dataclasses import dataclass

from .contracts import Evidence, record, unit_interval


@dataclass(frozen=True)
class TruthValue:
    strength: float
    confidence: float

    def __post_init__(self):
        unit_interval(self.strength)
        unit_interval(self.confidence)


@dataclass(frozen=True)
class TruthConversion:
    """Domain-specific calibration, fitted outside inference; no universal default."""

    calibration_id: str
    relationship_type: str
    slope: float
    intercept: float
    training_dataset_hash: str

    def likelihood_ratio(self, truth, relationship_type):
        if (
            relationship_type != self.relationship_type
            or not self.calibration_id
            or not self.training_dataset_hash
        ):
            raise ValueError("Missing or incompatible PLN conversion contract")
        return math.exp(max(-30, min(30, self.slope * truth.strength + self.intercept)))


def export_hypotheses(hypotheses, relations):
    """Data, not executable MeTTa. Posterior and PLN truth values remain separate fields."""
    return {
        "schema_version": 1,
        "interpretations": [record(h) for h in hypotheses],
        "relations": [record(r) for r in relations if r.status != "SUPERSEDED"],
        "semantics": {
            "probability": "normalized candidate posterior",
            "evidence_confidence": "separate evidence metadata",
            "relations": "attributed, qualified hypotheses; not asserted facts",
        },
    }


class CommandPLNReasoner:
    """Adapter for a configured local/remote-backend bridge speaking JSON on stdin/stdout.

    Output: {schema_version:1, evidence:[Evidence ...]}. The bridge owns PLN syntax
    and calibrated conversion. No subprocess shell and no automatic service launch.
    """

    def __init__(self, command, calibration_ids, max_output_bytes=1_000_000):
        if not command or not calibration_ids:
            raise ValueError(
                "PLN bridge requires a command and accepted calibration contracts"
            )
        self.command, self.calibration_ids = list(command), set(calibration_ids)
        self.max_output_bytes = max_output_bytes

    async def refine(self, hypotheses, relations, budget):
        budget.check()
        payload = json.dumps(
            export_hypotheses(hypotheses, relations), allow_nan=False
        ).encode()
        process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        communication = asyncio.create_task(process.communicate(payload))
        try:
            while not communication.done():
                budget.check()
                await asyncio.sleep(min(0.01, budget.remaining))
            stdout, stderr = await communication
            budget.check()
            if process.returncode:
                raise RuntimeError(
                    "PLN bridge failed: " + stderr[:2000].decode(errors="replace")
                )
            if len(stdout) > self.max_output_bytes:
                raise ValueError("PLN bridge output limit exceeded")
            output = json.loads(stdout)
            if output.get("schema_version") != 1:
                raise ValueError("Unsupported PLN bridge schema")
            evidence = [Evidence(**item) for item in output["evidence"]]
            allowed_spans = {h.span_id for h in hypotheses}
            for item in evidence:
                if (
                    item.calibration_id not in self.calibration_ids
                    or item.span_id not in allowed_spans
                ):
                    raise ValueError(
                        "PLN bridge returned uncalibrated or unrelated evidence"
                    )
            return evidence
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
            if not communication.done():
                communication.cancel()
            await asyncio.gather(communication, return_exceptions=True)
