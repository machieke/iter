"""Explicit supervised experience versions; unknowns are never promoted here."""

import copy
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .contracts import UNKNOWN, Prototype, digest, record, unit_interval
from .memory import ConceptMemory
from .representations import unit


@dataclass(frozen=True)
class LabeledExperience:
    observation_id: str
    concept_id: str
    space_id: str
    vector: list
    source_id: str
    source_reliability: float
    context_hash: str
    label_provenance: str
    supervision: str = "supervised"

    def __post_init__(self):
        unit_interval(self.source_reliability)
        vector = np.asarray(self.vector, dtype=float)
        if (
            not all(
                (
                    self.observation_id,
                    self.concept_id,
                    self.space_id,
                    self.source_id,
                    self.context_hash,
                    self.label_provenance,
                )
            )
            or self.concept_id == UNKNOWN
            or self.supervision not in {"supervised", "weakly-supervised"}
            or vector.ndim != 1
            or not len(vector)
            or not np.isfinite(vector).all()
            or np.linalg.norm(vector) < 1e-12
        ):
            raise ValueError("Experience requires explicit finite labeled provenance")


class ExperientialConceptMemory(ConceptMemory):
    def put(self, concept):
        super().put(copy.deepcopy(concept))
        if hasattr(self, "versions"):
            self.versions[concept.concept_id].append(record(concept))

    def __init__(self, concepts=()):
        super().__init__(copy.deepcopy(list(concepts)))
        self.observations = {}
        self.withdrawn = {}
        self.versions = defaultdict(list)
        self.events = []
        for key, value in self.concepts.items():
            self.versions[key].append(record(value))

    def add_experience(self, observation):
        if observation.concept_id not in self.concepts:
            raise ValueError("Experience requires an existing explicit concept ID")
        old = self.observations.get(observation.observation_id)
        if old is not None:
            if old != observation:
                raise ValueError("Experience observation IDs are immutable")
            return self.concepts[observation.concept_id]
        existing = [
            o for o in self.observations.values() if o.space_id == observation.space_id
        ]
        if existing and len(existing[0].vector) != len(observation.vector):
            raise ValueError("Dimension differs within one semantic space")
        self.observations[observation.observation_id] = copy.deepcopy(observation)
        self.events.append(
            dict(event="experience_added", observation_id=observation.observation_id)
        )
        return self._rebuild(observation.concept_id)

    def withdraw(self, observation_id, reason):
        if not reason or observation_id not in self.observations:
            raise ValueError("Withdrawal requires an existing observation and reason")
        if observation_id in self.withdrawn:
            return self.concepts[self.observations[observation_id].concept_id]
        self.withdrawn[observation_id] = reason
        self.events.append(
            dict(
                event="experience_withdrawn",
                observation_id=observation_id,
                reason=reason,
            )
        )
        return self._rebuild(self.observations[observation_id].concept_id)

    def _rebuild(self, concept_id):
        concept = copy.deepcopy(self.concepts[concept_id])
        concept.version += 1
        original = self.versions[concept_id][0]
        concept.semantic_prototypes = [
            Prototype(**copy.deepcopy(p)) for p in original["semantic_prototypes"]
        ]
        grouped = defaultdict(list)
        for key, o in self.observations.items():
            if o.concept_id == concept_id and key not in self.withdrawn:
                grouped[(o.space_id, o.supervision)].append(o)
        audit = []
        for (space, supervision), observations in sorted(grouped.items()):
            observations.sort(key=lambda o: o.observation_id)
            weights = np.array([o.source_reliability for o in observations])
            vectors = unit([o.vector for o in observations])
            if weights.sum() <= 0:
                continue
            centroid = np.average(vectors, axis=0, weights=weights)
            # A zero resultant is conflict, not a usable prototype.
            if np.linalg.norm(centroid) < 1e-12:
                audit.append(
                    dict(
                        space_id=space,
                        supervision=supervision,
                        status="CONFLICT_ZERO_RESULTANT",
                    )
                )
                continue
            dispersion = float(
                np.average(1 - vectors @ unit(centroid), weights=weights)
            )
            ids = [o.observation_id for o in observations]
            concept.semantic_prototypes.append(
                Prototype(
                    space,
                    centroid.tolist(),
                    ids,
                    domain="experience:" + supervision,
                    dispersion=dispersion,
                    native_embedding_id="experience-version:"
                    + digest([concept_id, concept.version, ids]),
                )
            )
            audit.append(
                dict(
                    space_id=space,
                    supervision=supervision,
                    support=len(ids),
                    sources=len({o.source_id for o in observations}),
                    dispersion=dispersion,
                    source_reliability_weighting="explicit weighted centroid; not a calibrated probability",
                    status="ACTIVE",
                )
            )
        concept.confidence_metadata["experiential_prototypes"] = audit
        concept.evidence_references = sorted(
            set(original["evidence_references"])
            | {
                k
                for k, o in self.observations.items()
                if o.concept_id == concept_id and k not in self.withdrawn
            }
        )
        self.put(concept)
        return concept

    def snapshot(self):
        return dict(
            schema_version=1,
            concepts=[record(c) for c in self.concepts.values()],
            observations=[asdict(o) for o in self.observations.values()],
            withdrawn=dict(self.withdrawn),
            versions=copy.deepcopy(dict(self.versions)),
            events=copy.deepcopy(self.events),
        )

    @classmethod
    def restore(cls, state):
        if state["schema_version"] != 1:
            raise ValueError("Unsupported experience schema")
        parsed = ConceptMemory.from_records(state["concepts"])
        result = cls(parsed.concepts.values())
        values = [LabeledExperience(**o) for o in state["observations"]]
        if len({o.observation_id for o in values}) != len(values):
            raise ValueError("Duplicate persisted experience ID")
        result.observations = {o.observation_id: o for o in values}
        result.withdrawn = dict(state["withdrawn"])
        if not result.withdrawn.keys() <= result.observations.keys():
            raise ValueError("Unknown persisted withdrawal")
        result.versions = defaultdict(list, copy.deepcopy(state["versions"]))
        result.events = copy.deepcopy(state["events"])
        for key, concept in result.concepts.items():
            versions = result.versions[key]
            if (
                not versions
                or versions[-1] != record(concept)
                or any(
                    a["version"] >= b["version"] for a, b in zip(versions, versions[1:])
                )
            ):
                raise ValueError("Invalid persistent concept version chain")
        return result
