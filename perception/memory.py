"""Concept retrieval and revisable evidence. Retrieval scores are never probabilities."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .alignment import normalize
from .contracts import (
    UNKNOWN,
    Concept,
    ConceptHypothesis,
    Evidence,
    Prototype,
    RelationHypothesis,
    digest,
    now,
    record,
)


class ConceptMemory:
    def __init__(self, concepts=()):
        self.concepts = {}
        for concept in concepts:
            self.put(concept)

    def put(self, concept):
        if concept.concept_id == UNKNOWN:
            raise ValueError(
                "The unknown hypothesis cannot be stored as a known concept"
            )
        previous = self.concepts.get(concept.concept_id)
        if previous and concept.version <= previous.version:
            raise ValueError("Concept updates require an increasing version")
        self.concepts[concept.concept_id] = concept

    def retrieve(self, surface, embeddings=(), limit=8, alias_gate=False):
        candidates = {}
        for concept in self.concepts.values():
            if concept.lifecycle_state in {"DEPRECATED", "MERGED"}:
                continue
            features = {
                "lexical": float(
                    surface.casefold() in {a.casefold() for a in concept.aliases}
                )
            }
            for embedding in embeddings:
                scores = [
                    float(normalize(embedding.vector) @ normalize(proto.vector))
                    for proto in concept.semantic_prototypes
                    if proto.space_id == embedding.space.space_id
                ]
                if scores:
                    # Several native/aligned vectors in one target space are correlated views.
                    key = embedding.provenance.get(
                        "native_space_id", embedding.space.space_id
                    )
                    features[key] = max(scores)
            model_scores = [
                value for key, value in features.items() if key != "lexical"
            ]
            if model_scores:
                features["score"] = float(np.mean(model_scores))
            if features["lexical"] or len(features) > 1:
                candidates[concept.concept_id] = features
        ordered = sorted(
            candidates,
            key=lambda c: (
                -candidates[c]["lexical"],
                -max([v for k, v in candidates[c].items() if k != "lexical"] or [-1]),
                c,
            ),
        )
        if alias_gate and any(candidates[c]["lexical"] for c in ordered):
            ordered = [c for c in ordered if candidates[c]["lexical"]]
        result = {c: candidates[c] for c in ordered[:limit]}
        result[UNKNOWN] = {"lexical": 0.0, "unknown": 1.0}
        return result

    @classmethod
    def from_records(cls, records):
        concepts = []
        for item in records:
            item = dict(item)
            item["semantic_prototypes"] = [
                Prototype(**p) for p in item.get("semantic_prototypes", [])
            ]
            concepts.append(Concept(**item))
        return cls(concepts)


class WorkingMemory:
    def __init__(
        self, unknown_prior=0.2, grounding_threshold=0.95, confidence_threshold=0.8
    ):
        if not 0 < unknown_prior < 1:
            raise ValueError("Unknown prior must be strictly between zero and one")
        self.unknown_prior = unknown_prior
        self.grounding_threshold, self.confidence_threshold = (
            grounding_threshold,
            confidence_threshold,
        )
        self.candidates, self.evidence, self.hypotheses, self.relations = {}, {}, {}, {}
        self.history = []
        self.version = 0

    def activate(self, span_id, candidates):
        known = sorted(set(candidates) - {UNKNOWN})
        self.candidates[span_id] = known + [UNKNOWN]
        # A likelihood vector calibrated for another candidate set cannot be
        # extended with implicit neutral likelihoods for newly added candidates.
        for item in self.evidence.values():
            if (
                item.span_id == span_id
                and item.active
                and set(item.likelihoods) != set(self.candidates[span_id])
            ):
                item.active = False
                self.history.append(
                    {
                        "event": "evidence_retracted",
                        "id": item.evidence_id,
                        "reason": "candidate set changed",
                        "timestamp": now(),
                    }
                )
        return self._revise(span_id, "candidate activation")

    def replace_evidence(self, evidence, candidates=None, retract_ids=()):
        """Atomically replace a contextual snapshot, retaining its evidence history.

        A snapshot already includes its previous context. Multiplying it by the
        old snapshot double-counts observations; retract-then-add also exposes a
        spurious intermediate prior. Recompute once after the complete mutation.
        """
        selected = sorted(
            set(
                candidates
                if candidates is not None
                else self.candidates.get(evidence.span_id, [])
            )
            - {UNKNOWN}
        ) + [UNKNOWN]
        if set(evidence.likelihoods) != set(selected) or not evidence.active:
            raise ValueError("Replacement evidence must cover the active candidate set")
        explicit_retractions = set(retract_ids)
        if evidence.evidence_id in explicit_retractions or any(
            identifier not in self.evidence
            or self.evidence[identifier].span_id != evidence.span_id
            for identifier in explicit_retractions
        ):
            raise ValueError(
                "Correction retractions must reference existing evidence for this span"
            )
        existing = self.evidence.get(evidence.evidence_id)
        if existing:
            old, new = record(existing), record(evidence)
            old.pop("active")
            new.pop("active")
            if old != new:
                raise ValueError("Evidence IDs are immutable")
        self.candidates[evidence.span_id] = selected
        for item in self.evidence.values():
            if (
                item.span_id != evidence.span_id
                or not item.active
                or item.evidence_id == evidence.evidence_id
            ):
                continue
            same_snapshot_family = (
                item.kind == evidence.kind
                and item.correlation_group == evidence.correlation_group
            )
            incompatible = set(item.likelihoods) != set(selected)
            if (
                same_snapshot_family
                or incompatible
                or item.evidence_id in explicit_retractions
            ):
                item.active = False
                self.history.append(
                    {
                        "event": "evidence_retracted",
                        "id": item.evidence_id,
                        "reason": "replaced atomically by " + evidence.evidence_id,
                        "timestamp": now(),
                    }
                )
        if existing is None or not existing.active:
            self.evidence[evidence.evidence_id] = evidence
            self.history.append(
                {
                    "event": "evidence_added"
                    if existing is None
                    else "evidence_reactivated",
                    "evidence": record(evidence),
                    "timestamp": now(),
                }
            )
        return self._revise(evidence.span_id, "contextual evidence replacement")

    def add_evidence(self, evidence):
        if evidence.span_id not in self.candidates:
            raise ValueError("Activate a span before supplying evidence")
        if set(evidence.likelihoods) != set(self.candidates[evidence.span_id]):
            raise ValueError(
                "Evidence must include all active hypotheses, including unknown"
            )
        old = self.evidence.get(evidence.evidence_id)
        if old is not None:
            if record(old) != record(evidence):
                raise ValueError(
                    "Evidence IDs are immutable; retract and issue a new version"
                )
            return self.hypotheses[evidence.span_id]
        self.evidence[evidence.evidence_id] = evidence
        self.history.append(
            {
                "event": "evidence_added",
                "evidence": record(evidence),
                "timestamp": now(),
            }
        )
        return self._revise(evidence.span_id, "new evidence")

    def retract(self, evidence_id, reason):
        evidence = self.evidence[evidence_id]
        evidence.active = False
        self.history.append(
            {
                "event": "evidence_retracted",
                "id": evidence_id,
                "reason": reason,
                "timestamp": now(),
            }
        )
        return self._revise(evidence.span_id, reason)

    def add_relation(self, relation):
        self.relations[relation.relation_id] = relation

    def _groups(self, span_id):
        """Connected components of overlapping observations OR declared correlation groups."""
        groups = []
        for evidence in self.evidence.values():
            if evidence.span_id != span_id or not evidence.active:
                continue
            overlapping = [
                g
                for g in groups
                if any(
                    e.correlation_group == evidence.correlation_group
                    or set(e.observation_ids) & set(evidence.observation_ids)
                    for e in g
                )
            ]
            merged = [evidence]
            for group in overlapping:
                groups.remove(group)
                merged.extend(group)
            groups.append(merged)
        return groups

    def _revise(self, span_id, reason):
        candidates = self.candidates[span_id]
        prior = (
            {
                c: (
                    (1 - self.unknown_prior) / (len(candidates) - 1)
                    if c != UNKNOWN
                    else self.unknown_prior
                )
                for c in candidates
            }
            if len(candidates) > 1
            else {UNKNOWN: 1.0}
        )
        logs = {c: math.log(p) for c, p in prior.items()}
        groups = self._groups(span_id)
        confidence_complement = 1.0
        for group in groups:
            # Reissued copies of one calibrated observation must not overweight
            # that view when other (possibly contradictory) views share its group.
            unique = {}
            for item in group:
                reference = math.log(item.likelihoods[UNKNOWN])
                fingerprint = (
                    item.kind,
                    item.calibration_id,
                    tuple(sorted(set(item.observation_ids))),
                    tuple(
                        (c, round(math.log(value) - reference, 12))
                        for c, value in sorted(item.likelihoods.items())
                    ),
                )
                if (
                    fingerprint not in unique
                    or item.confidence > unique[fingerprint].confidence
                ):
                    unique[fingerprint] = item
            group = list(unique.values())
            total = sum(e.confidence for e in group)
            if not total:
                continue
            # Conservative log opinion pool within dependent evidence, not a product.
            for candidate in candidates:
                logs[candidate] += (
                    sum(
                        e.confidence * math.log(e.likelihoods.get(candidate, 1.0))
                        for e in group
                    )
                    / total
                )
            confidence_complement *= 1 - max(e.confidence for e in group)
        weights = {c: math.exp(v - max(logs.values())) for c, v in logs.items()}
        norm = sum(weights.values())
        confidence = 1 - confidence_complement
        previous = self.hypotheses.get(span_id, [])
        old_distribution = [
            (h.candidate_concept_id, h.probability, h.evidence_confidence, h.status)
            for h in previous
        ]
        updated = []
        for candidate in candidates:
            probability = weights[candidate] / norm
            status = (
                "DEFERRED"
                if candidate == UNKNOWN
                else "PROVISIONALLY_GROUNDED"
                if probability >= self.grounding_threshold
                and confidence >= self.confidence_threshold
                else "REJECTED"
                if probability < 0.01 and confidence >= self.confidence_threshold
                else "ACTIVE"
            )
            evidence = [e for group in groups for e in group]
            updated.append(
                ConceptHypothesis(
                    "hypothesis:" + digest([span_id, candidate]),
                    span_id,
                    candidate,
                    probability,
                    confidence,
                    [
                        e.evidence_id
                        for e in evidence
                        if e.likelihoods.get(candidate, 1) > 1
                    ],
                    [
                        e.evidence_id
                        for e in evidence
                        if e.likelihoods.get(candidate, 1) < 1
                    ],
                    status,
                )
            )
        self.hypotheses[span_id] = updated
        if old_distribution != [
            (h.candidate_concept_id, h.probability, h.evidence_confidence, h.status)
            for h in updated
        ]:
            self.version += 1
            self.history.append(
                {
                    "event": "revision",
                    "span_id": span_id,
                    "reason": reason,
                    "before": [record(h) for h in previous],
                    "after": [record(h) for h in updated],
                    "version": self.version,
                    "timestamp": now(),
                }
            )
            changed = {span_id} | {h.hypothesis_id for h in previous}
            # Transitively invalidate conclusions. The reasoner must explicitly re-establish them.
            while True:
                invalidated = [
                    r
                    for r in self.relations.values()
                    if r.status != "SUPERSEDED" and set(r.dependencies) & changed
                ]
                if not invalidated:
                    break
                for relation in invalidated:
                    relation.status = "SUPERSEDED"
                    changed.add(relation.relation_id)
                    self.history.append(
                        {
                            "event": "relation_invalidated",
                            "id": relation.relation_id,
                            "reason": reason,
                            "version": self.version,
                        }
                    )
        return updated

    def snapshot(self):
        return {
            "schema_version": 1,
            "unknown_prior": self.unknown_prior,
            "grounding_threshold": self.grounding_threshold,
            "confidence_threshold": self.confidence_threshold,
            "candidates": self.candidates,
            "evidence": [record(e) for e in self.evidence.values()],
            "hypotheses": {
                k: [record(h) for h in v] for k, v in self.hypotheses.items()
            },
            "relations": [record(r) for r in self.relations.values()],
            "history": self.history,
            "version": self.version,
        }

    @classmethod
    def restore(cls, state):
        if state.get("schema_version") != 1:
            raise ValueError("Unsupported working-memory schema")
        result = cls(
            state["unknown_prior"],
            state["grounding_threshold"],
            state["confidence_threshold"],
        )
        result.candidates = state["candidates"]
        result.evidence = {e["evidence_id"]: Evidence(**e) for e in state["evidence"]}
        result.hypotheses = {
            k: [ConceptHypothesis(**h) for h in v]
            for k, v in state["hypotheses"].items()
        }
        result.relations = {
            r["relation_id"]: RelationHypothesis(**r) for r in state["relations"]
        }
        result.history, result.version = state["history"], state["version"]
        return result


class UnknownBuffer:
    """Conservative discovery proposals; promotion is an explicit evidence decision."""

    def __init__(self):
        self.observations = {}

    def observe(self, observation_id, embedding, source_id, surface):
        self.observations[(observation_id, embedding.space.space_id)] = {
            "observation_id": observation_id,
            "space_id": embedding.space.space_id,
            "vector": embedding.vector,
            "source_id": source_id,
            "surface": surface,
        }

    def propose(self, minimum_observations=3, minimum_sources=2, similarity=0.9):
        by_space = defaultdict(list)
        for observation in self.observations.values():
            by_space[observation["space_id"]].append(observation)
        proposals = []
        for space, observations in by_space.items():
            clusters = []
            for observation in observations:
                # Complete-link threshold avoids chaining unrelated endpoints into one concept.
                cluster = next(
                    (
                        c
                        for c in clusters
                        if all(
                            float(
                                normalize(o["vector"])
                                @ normalize(observation["vector"])
                            )
                            >= similarity
                            for o in c
                        )
                    ),
                    None,
                )
                if cluster is None:
                    clusters.append([observation])
                else:
                    cluster.append(observation)
            for cluster in clusters:
                ids = {o["observation_id"] for o in cluster}
                if (
                    len(ids) >= minimum_observations
                    and len({o["source_id"] for o in cluster}) >= minimum_sources
                ):
                    proposals.append(
                        {
                            "proposal_id": "proposal:" + digest([space, sorted(ids)]),
                            "space_id": space,
                            "observation_ids": sorted(ids),
                            "aliases": sorted({o["surface"] for o in cluster}),
                            "status": "PROPOSED",
                            "requires": "cross-model comparison and existing-concept review",
                        }
                    )
        return proposals
