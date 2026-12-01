"""Versioned, JSON-compatible contracts; no model or database dependency."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple

SCHEMA_VERSION = 1
UNKNOWN = "__unknown__"
SPAN_TYPES = {
    "ENTITY",
    "CONCEPT",
    "PROPERTY",
    "ACTION",
    "EVENT",
    "RELATION",
    "REFERENCE",
    "NEGATION",
    "QUANTITY",
    "MODALITY",
    "UNKNOWN",
}
STATES = {
    "ACTIVE",
    "DEFERRED",
    "PROVISIONALLY_GROUNDED",
    "GROUNDED",
    "REJECTED",
    "SUPERSEDED",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def uid(prefix: str) -> str:
    return prefix + ":" + uuid.uuid4().hex


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def record(value: Any) -> dict:
    return asdict(value)


def unit_interval(value: float) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite value between zero and one")


@dataclass(frozen=True)
class Message:
    message_id: str
    channel_id: str
    source_id: str
    timestamp: str
    content: str
    conversation_id: str
    provenance: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported message schema")
        if not all(
            isinstance(x, str) and x
            for x in (
                self.message_id,
                self.channel_id,
                self.source_id,
                self.timestamp,
                self.conversation_id,
            )
        ):
            raise ValueError("Message identifiers and timestamp are required")
        if not isinstance(self.content, str):
            raise ValueError("Message content must be text")


@dataclass(frozen=True)
class OffsetMapping:
    message_id: str
    original_start: int
    original_end: int
    assembled_start: int
    assembled_end: int


@dataclass(frozen=True)
class Context:
    context_id: str
    text: str
    mappings: List[OffsetMapping]
    message_ids: List[str]
    provenance: dict = field(default_factory=dict)

    def locate(self, message_id: str, start: int, end: int) -> Tuple[int, int]:
        for item in self.mappings:
            if (
                item.message_id == message_id
                and item.original_start <= start < end <= item.original_end
            ):
                delta = item.assembled_start - item.original_start
                return start + delta, end + delta
        raise ValueError("Span is outside the assembled context")


@dataclass
class SemanticSpan:
    span_id: str
    message_id: str
    start_offset: int
    end_offset: int
    surface_form: str
    span_type: str = "UNKNOWN"
    parent_span_ids: List[str] = field(default_factory=list)
    related_span_ids: List[str] = field(default_factory=list)
    extraction_confidence: float = 0.0
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.span_type not in SPAN_TYPES
            or not 0 <= self.start_offset < self.end_offset
        ):
            raise ValueError("Invalid semantic span")
        unit_interval(self.extraction_confidence)


@dataclass(frozen=True)
class SemanticSpace:
    model_id: str
    model_revision: str
    layer_id: str
    pooling_strategy: str
    dimension: int
    normalization: str = "l2"
    preprocessing: str = "unaltered-text-v1"

    def __post_init__(self):
        if self.dimension < 1 or not self.model_revision:
            raise ValueError(
                "Space requires a positive dimension and explicit revision"
            )

    @property
    def space_id(self) -> str:
        return "space:" + digest(record(self))


@dataclass
class ContextualEmbedding:
    embedding_id: str
    span_id: str
    space: SemanticSpace
    vector: List[float]
    context_reference: str
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.vector) != self.space.dimension or not all(
            math.isfinite(x) for x in self.vector
        ):
            raise ValueError("Embedding shape or values do not match its space")


@dataclass
class Prototype:
    space_id: str
    vector: List[float]
    observation_ids: List[str]
    domain: str = "unspecified"
    dispersion: float = 0.0
    native_embedding_id: Optional[str] = None
    transformation_ids: List[str] = field(default_factory=list)


@dataclass
class Concept:
    concept_id: str
    aliases: List[str]
    definitions: List[str] = field(default_factory=list)
    concept_types: List[str] = field(default_factory=list)
    semantic_prototypes: List[Prototype] = field(default_factory=list)
    relationships: List[dict] = field(default_factory=list)
    evidence_references: List[str] = field(default_factory=list)
    confidence_metadata: dict = field(default_factory=dict)
    lifecycle_state: str = "PROPOSED"
    version: int = 1
    external_ids: dict = field(default_factory=dict)


@dataclass
class Evidence:
    evidence_id: str
    span_id: str
    kind: str
    likelihoods: Dict[str, float]
    confidence: float
    correlation_group: str
    calibration_id: str
    observation_ids: List[str]
    provenance: dict = field(default_factory=dict)
    active: bool = True

    def __post_init__(self):
        unit_interval(self.confidence)
        if (
            not self.correlation_group
            or not self.calibration_id
            or not self.observation_ids
        ):
            raise ValueError(
                "Evidence requires dependence, calibration and observation provenance"
            )
        for value in self.likelihoods.values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Likelihoods must be finite and strictly positive")


@dataclass
class ConceptHypothesis:
    hypothesis_id: str
    span_id: str
    candidate_concept_id: str
    probability: float
    evidence_confidence: float
    supporting_evidence: List[str] = field(default_factory=list)
    contradicting_evidence: List[str] = field(default_factory=list)
    status: str = "ACTIVE"
    last_updated: str = field(default_factory=now)


@dataclass
class RelationHypothesis:
    relation_id: str
    message_id: str
    subject_span_id: str
    predicate: str
    object_span_id: str
    qualifiers: dict
    evidence_references: List[str]
    dependencies: List[str] = field(default_factory=list)
    status: str = "ACTIVE"
    provenance: dict = field(default_factory=dict)


@dataclass
class PerceptionUpdate:
    message_id: str
    stage: str
    spans: List[dict] = field(default_factory=list)
    hypotheses: List[dict] = field(default_factory=list)
    relations: List[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION


class SpanExtractor(Protocol):
    def extract(
        self, message: Message
    ) -> Tuple[List[SemanticSpan], List[RelationHypothesis]]: ...


class ContextualEncoder(Protocol):
    def capabilities(self) -> dict: ...
    def encode_spans(
        self, context: Context, spans: List[SemanticSpan]
    ) -> List[ContextualEmbedding]: ...


class Reasoner(Protocol):
    async def refine(
        self,
        hypotheses: List[ConceptHypothesis],
        relations: List[RelationHypothesis],
        budget: Any,
    ) -> List[Evidence]: ...
