"""Opt-in calibrated packets with atomic, dependency-aware revision and tombstones."""

import copy
import re
from dataclasses import asdict, dataclass, field

from .contracts import UNKNOWN, Evidence, digest, unit_interval
from .memory import WorkingMemory


@dataclass(frozen=True)
class EvidencePacket:
    span_id: str
    observation_ids: list
    source_id: str
    timestamp: str
    likelihoods: dict
    calibration_id: str
    correlation_group: str
    likelihood_confidence: float = 1.0
    source_reliability: float = 0.5
    kind: str = "clue"
    polarity: str = "unspecified"
    modality: str = "unspecified"
    scope: dict = field(default_factory=dict)
    coreference_hypotheses: list = field(default_factory=list)
    transformation_path: list = field(default_factory=list)
    dependencies: list = field(default_factory=list)
    retracts: list = field(default_factory=list)

    def __post_init__(self):
        unit_interval(self.likelihood_confidence)
        unit_interval(self.source_reliability)
        if (
            not self.span_id
            or not self.source_id
            or not self.timestamp
            or not self.observation_ids
        ):
            raise ValueError("Packet provenance is incomplete")
        if self.polarity not in {"positive", "negative", "unspecified"}:
            raise ValueError("Invalid polarity annotation")
        if self.kind not in {"clue", "snapshot", "displacement", "relational"}:
            raise ValueError("Invalid packet kind")
        # Reuse the validated likelihood contract; source reliability is separate
        # metadata, not silently multiplied into a posterior or likelihood.
        self.to_evidence()

    @property
    def packet_id(self):
        return "packet:" + digest(asdict(self))

    def to_evidence(self):
        return Evidence(
            self.packet_id,
            self.span_id,
            self.kind,
            dict(self.likelihoods),
            self.likelihood_confidence,
            self.correlation_group,
            self.calibration_id,
            list(self.observation_ids),
            {
                "packet": asdict(self),
                "source_reliability_semantics": "separate, unconverted metadata",
            },
        )


class EvidenceLedger:
    def __init__(self, memory, calibration_ids, max_dependencies=2048):
        if not calibration_ids:
            raise ValueError("Accepted likelihood calibration IDs are required")
        self.memory, self.calibration_ids = memory, set(calibration_ids)
        self.max_dependencies = max_dependencies
        self.packets, self.retired = {}, set()

    def apply(self, packet, candidates):
        identifier = packet.packet_id
        if identifier in self.packets:
            return {"replay": True, "affected": [], "retired": []}
        if packet.calibration_id not in self.calibration_ids:
            raise ValueError("Packet likelihoods have an unaccepted calibration")
        if len(packet.dependencies) + len(packet.retracts) > self.max_dependencies:
            raise ValueError("Packet dependency budget exceeded")
        if any(d not in self.packets or d in self.retired for d in packet.dependencies):
            raise ValueError("Packet depends on unavailable or retracted evidence")
        if any(r not in self.packets for r in packet.retracts):
            raise ValueError("Retraction references unknown evidence")
        selected = sorted(set(candidates) - {UNKNOWN}) + [UNKNOWN]
        if set(packet.likelihoods) != set(selected):
            raise ValueError("Packet likelihoods must match the complete candidate set")
        # Mutate a private transaction and publish once; no transient prior state
        # or half-retracted dependency graph can escape through callbacks.
        transaction = WorkingMemory.restore(copy.deepcopy(self.memory.snapshot()))
        retired = set(packet.retracts)
        for key, old in self.packets.items():
            if old.span_id == packet.span_id and key not in self.retired:
                changed_candidates = set(old.likelihoods) != set(selected)
                replaced_snapshot = (
                    old.kind == packet.kind == "snapshot"
                    and old.correlation_group == packet.correlation_group
                )
                if changed_candidates or replaced_snapshot:
                    retired.add(key)
        while True:
            dependents = {
                key
                for key, old in self.packets.items()
                if key not in retired | self.retired and set(old.dependencies) & retired
            }
            if not dependents:
                break
            retired.update(dependents)
        if set(packet.dependencies) & retired:
            raise ValueError("A correction cannot depend on the evidence it retracts")
        affected = {packet.span_id}
        for key in sorted(retired):
            item = transaction.evidence[key]
            item.active = False
            affected.add(item.span_id)
            transaction.history.append(
                {"event": "packet_retracted", "id": key, "by": identifier}
            )
        transaction.candidates[packet.span_id] = selected
        for item in transaction.evidence.values():
            if (
                item.span_id == packet.span_id
                and item.active
                and set(item.likelihoods) != set(selected)
            ):
                item.active = False
                transaction.history.append(
                    {
                        "event": "evidence_retracted",
                        "id": item.evidence_id,
                        "reason": "candidate contract invalidation",
                    }
                )
        transaction.evidence[identifier] = packet.to_evidence()
        transaction.history.append({"event": "packet_added", "id": identifier})
        for span in sorted(affected):
            transaction._revise(span, "atomic packet transaction")
        self.memory.__dict__.update(transaction.__dict__)
        self.packets[identifier] = copy.deepcopy(packet)
        self.retired.update(retired)
        return {
            "replay": False,
            "affected": sorted(affected),
            "retired": sorted(retired),
        }

    def activate(self, span_id, candidates):
        selected = sorted(set(candidates) - {UNKNOWN}) + [UNKNOWN]
        if self.memory.candidates.get(span_id) == selected:
            return self.memory.hypotheses[span_id]
        retired = {
            k
            for k, p in self.packets.items()
            if p.span_id == span_id and k not in self.retired
        }
        while True:
            extra = {
                k
                for k, p in self.packets.items()
                if k not in retired | self.retired and set(p.dependencies) & retired
            }
            if not extra:
                break
            retired.update(extra)
        transaction = WorkingMemory.restore(copy.deepcopy(self.memory.snapshot()))
        affected = {span_id}
        for key in sorted(retired):
            transaction.evidence[key].active = False
            affected.add(transaction.evidence[key].span_id)
        transaction.candidates[span_id] = selected
        for item in transaction.evidence.values():
            if item.span_id == span_id and set(item.likelihoods) != set(selected):
                item.active = False
        for span in sorted(affected):
            transaction._revise(span, "candidate contract invalidation")
        self.memory.__dict__.update(transaction.__dict__)
        self.retired.update(retired)
        return self.memory.hypotheses[span_id]

    def snapshot(self):
        return {
            "schema_version": 1,
            "calibration_ids": sorted(self.calibration_ids),
            "max_dependencies": self.max_dependencies,
            "packets": [asdict(p) for p in self.packets.values()],
            "retired": sorted(self.retired),
        }

    @classmethod
    def restore(cls, memory, state):
        if state["schema_version"] != 1:
            raise ValueError("Unknown packet ledger schema")
        result = cls(memory, state["calibration_ids"], state["max_dependencies"])
        result.packets = {
            p.packet_id: p for item in state["packets"] if (p := EvidencePacket(**item))
        }
        result.retired = set(state["retired"])
        if (
            not result.retired <= result.packets.keys()
            or not result.packets.keys() <= memory.evidence.keys()
        ):
            raise ValueError("Ledger and working-memory persistence disagree")
        return result


class QualifierCoreferenceAdapter:
    """Optional generic heuristic; outputs alternatives, not calibrated evidence.

    Negation scope is a sentence-level hypothesis. Nearest compatible surface
    mentions are proposals; this adapter does not claim semantic coreference.
    """

    def extract(self, message, preceding_spans=()):
        text = message.content
        negative = list(
            re.finditer(r"\b(?:not|never|no|neither|without)\b", text, re.I)
        )
        modal = list(
            re.finditer(
                r"\b(?:may|might|could|possibly|allegedly|reportedly)\b", text, re.I
            )
        )
        corrections = list(
            re.finditer(r"\b(?:actually|correction|instead|rather)\b", text, re.I)
        )
        references = []
        recent = list(preceding_spans)[-4:]
        for pronoun in re.finditer(r"\b(?:it|they|he|she|this|that)\b", text, re.I):
            references.append(
                dict(
                    start=pronoun.start(),
                    end=pronoun.end(),
                    alternatives=[s.span_id for s in reversed(recent)],
                    unresolved=True,
                    method="nearest-mention-heuristic",
                )
            )
        return dict(
            polarity="negative" if negative else "positive",
            modality="qualified" if modal else "asserted",
            scope={
                "start": 0,
                "end": len(text),
                "method": "whole-message-scope-hypothesis",
            },
            coreference_hypotheses=references,
            correction_cue=bool(corrections),
            source_id=message.source_id,
            automatic=True,
            calibrated=False,
        )
