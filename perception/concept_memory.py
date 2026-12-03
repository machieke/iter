"""Opt-in versioned concept memory with backend-neutral immutable event contracts.

No ingestion hook calls this module. Registration imports explicit existing
symbolic identities; retrieval and hypotheses never create or promote concepts.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .contracts import UNKNOWN, digest


class ConflictError(RuntimeError):
    pass


class StaleViewError(ValueError):
    pass


class EventBackend(Protocol):
    def events(self) -> list: ...
    def append(self, payload: dict, expected_head: str) -> str: ...


def checked_events(events):
    previous = ""
    for sequence, event in enumerate(events, 1):
        value = {k: event[k] for k in ("sequence", "previous", "payload")}
        if (
            value["sequence"] != sequence
            or value["previous"] != previous
            or digest(value) != event["hash"]
        ):
            raise ValueError("Corrupt or reordered concept-memory journal")
        previous = event["hash"]
    return previous


class MemoryBackend:
    def __init__(self):
        self._events = []
        self._lock = threading.RLock()

    def events(self):
        with self._lock:
            return copy.deepcopy(self._events)

    def append(self, payload, expected_head):
        with self._lock:
            head = checked_events(self._events)
            if head != expected_head:
                raise ConflictError("Concurrent concept-memory update")
            event = dict(
                sequence=len(self._events) + 1,
                previous=head,
                payload=copy.deepcopy(payload),
            )
            event["hash"] = digest(event)
            self._events.append(event)
            return event["hash"]


class SQLiteBackend:
    def __init__(self, path):
        self.path = str(Path(path))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS concept_events (sequence INTEGER PRIMARY KEY, event TEXT NOT NULL)"
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def events(self):
        with self._connect() as connection:
            return [
                json.loads(row[0])
                for row in connection.execute(
                    "SELECT event FROM concept_events ORDER BY sequence"
                )
            ]

    def append(self, payload, expected_head):
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT sequence,event FROM concept_events ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            sequence, head = (row[0], json.loads(row[1])["hash"]) if row else (0, "")
            if head != expected_head:
                raise ConflictError("Concurrent concept-memory update")
            event = dict(
                sequence=sequence + 1, previous=head, payload=copy.deepcopy(payload)
            )
            event["hash"] = digest(event)
            connection.execute(
                "INSERT INTO concept_events VALUES (?,?)",
                (sequence + 1, json.dumps(event, sort_keys=True, allow_nan=False)),
            )
            return event["hash"]


@dataclass(frozen=True)
class ViewContract:
    model: str
    revision: str
    layer: str
    pooling: str
    carrier: str
    normalization: str
    width: int
    precision: str
    transform_id: str = "original"

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "width":
                if type(value) is not int or value < 1:
                    raise ValueError("View requires a positive exact width")
            elif not isinstance(value, str) or not value:
                raise ValueError("Every representation contract field is required")
        if self.precision not in {"float64", "float32", "bfloat16", "float16"}:
            raise ValueError("Unknown representation precision identity")

    @property
    def identity(self):
        return "view-contract:" + digest(asdict(self))


class ConceptMemory:
    def __init__(self, backend: EventBackend):
        self.backend = backend

    def snapshot(self):
        events = self.backend.events()
        head = checked_events(events)
        state = dict(
            concepts={},
            concept_history={},
            views={},
            active={},
            transforms={},
            hypotheses={},
            head=head,
        )
        for event in events:
            p = event["payload"]
            kind = p["kind"]
            if kind == "concept":
                c = p["value"]
                state["concepts"][c["id"]] = c
                state["concept_history"].setdefault(c["id"], []).append(c)
            elif kind == "transform":
                state["transforms"][p["value"]["id"]] = p["value"]
            elif kind == "retire-transform":
                state["transforms"][p["id"]]["active"] = False
            elif kind == "view":
                v = p["value"]
                state["views"][v["id"]] = v
                state["active"][p["slot_key"]] = v["id"]
            elif kind == "activate":
                state["active"][p["slot_key"]] = p["view_id"]
            elif kind == "hypothesis":
                state["hypotheses"][p["value"]["id"]] = p["value"]
            else:
                raise ValueError("Unknown concept-memory event")
        return copy.deepcopy(state)

    def register_existing(
        self,
        concept_id,
        aliases,
        definitions,
        provenance,
        *,
        relations=(),
        experiences=(),
        expected_version=None,
    ):
        if (
            not isinstance(concept_id, str)
            or not concept_id
            or concept_id == UNKNOWN
            or concept_id.startswith("hypothesis:")
        ):
            raise ValueError(
                "Explicit persistent ConceptID required; hypotheses/UNKNOWN are separate"
            )
        if not provenance.get("source") or not provenance.get("external_id"):
            raise ValueError(
                "Registration requires independent source identity provenance"
            )
        if not aliases or any(not isinstance(x, str) or not x for x in aliases):
            raise ValueError("Nonempty aliases required")
        if any(not isinstance(x, str) for x in definitions):
            raise ValueError("Definitions must be text")
        state = self.snapshot()
        old = state["concepts"].get(concept_id)
        version = old["version"] if old else 0
        if old is not None and expected_version != version:
            raise ConflictError("Concept updates require the current version")
        if old is None and expected_version not in (None, 0):
            raise ConflictError("Unexpected initial concept version")
        value = dict(
            id=concept_id,
            aliases=sorted(set(aliases)),
            definitions=list(definitions),
            provenance=copy.deepcopy(provenance),
            relations=copy.deepcopy(list(relations)),
            experiences=copy.deepcopy(list(experiences)),
            version=version + 1,
            registration="explicit-existing-identity",
            automatic_promotion=False,
        )
        self.backend.append(dict(kind="concept", value=value), state["head"])
        return value["version"]

    def register_transform(
        self, transform_id, source: ViewContract, target: ViewContract, parameter_sha256
    ):
        state = self.snapshot()
        if (
            transform_id == "original"
            or target.transform_id != transform_id
            or not parameter_sha256
            or len(parameter_sha256) != 64
        ):
            raise ValueError("Pinned derived transform contract required")
        if any(c not in "0123456789abcdef" for c in parameter_sha256):
            raise ValueError("Invalid parameter checksum")
        value = dict(
            id=transform_id,
            source=source.identity,
            target=target.identity,
            parameter_sha256=parameter_sha256,
            active=True,
        )
        if transform_id in state["transforms"]:
            if state["transforms"][transform_id] != value:
                raise ValueError(
                    "Transform identities are immutable; register a new version"
                )
            return transform_id
        self.backend.append(dict(kind="transform", value=value), state["head"])
        return transform_id

    def retire_transform(self, transform_id):
        state = self.snapshot()
        if transform_id not in state["transforms"]:
            raise KeyError(transform_id)
        self.backend.append(
            dict(kind="retire-transform", id=transform_id), state["head"]
        )

    @staticmethod
    def _slot(concept_id, slot):
        if not isinstance(slot, str) or not slot:
            raise ValueError("Logical representation slot is required")
        return digest([concept_id, slot])

    @staticmethod
    def _check_view(state, view):
        contract = ViewContract(**view["contract"])
        if contract.transform_id != "original":
            transform = state["transforms"].get(contract.transform_id)
            parent = state["views"].get(view["parent"])
            if (
                not transform
                or not transform["active"]
                or parent is None
                or parent["concept_id"] != view["concept_id"]
            ):
                raise StaleViewError("Missing/retired transform or source view")
            if (
                transform["source"] != ViewContract(**parent["contract"]).identity
                or transform["target"] != contract.identity
            ):
                raise StaleViewError("Derived representation contract is stale")
            ConceptMemory._check_view(state, parent)

    def put_view(
        self,
        concept_id,
        slot,
        contract: ViewContract,
        vector,
        provenance,
        *,
        parent=None,
    ):
        state = self.snapshot()
        if concept_id not in state["concepts"]:
            raise KeyError("Views cannot create concepts")
        values = [float(x) for x in vector]
        if len(values) != contract.width or not all(math.isfinite(x) for x in values):
            raise ValueError("Vector must match its exact finite-width contract")
        if not provenance:
            raise ValueError("Representation provenance required")
        if (contract.transform_id == "original") != (parent is None):
            raise ValueError(
                "Original vectors have no parent; derived views require one"
            )
        value = dict(
            concept_id=concept_id,
            contract=asdict(contract),
            vector=values,
            provenance=copy.deepcopy(provenance),
            parent=parent,
        )
        value["id"] = "concept-view:" + digest(value)
        self._check_view(state, value)
        self.backend.append(
            dict(kind="view", value=value, slot_key=self._slot(concept_id, slot)),
            state["head"],
        )
        return value["id"]

    def get_view(self, concept_id, slot, expected: ViewContract = None):
        state = self.snapshot()
        view_id = state["active"].get(self._slot(concept_id, slot))
        if view_id is None:
            return None
        view = state["views"][view_id]
        self._check_view(state, view)
        if (
            expected is not None
            and ViewContract(**view["contract"]).identity != expected.identity
        ):
            raise StaleViewError(
                "Active model revision/representation differs from requested contract"
            )
        return view

    def rollback_view(self, concept_id, slot, view_id):
        state = self.snapshot()
        view = state["views"].get(view_id)
        if view is None or view["concept_id"] != concept_id:
            raise ValueError("Rollback target must be an existing view of this concept")
        self._check_view(state, view)
        self.backend.append(
            dict(
                kind="activate", slot_key=self._slot(concept_id, slot), view_id=view_id
            ),
            state["head"],
        )

    def hypotheses(self, identifier, candidates, decision, provenance):
        state = self.snapshot()
        if decision not in {"UNRESOLVED", "ABSTAIN", "CANDIDATE"}:
            raise ValueError("Hypotheses cannot promote persistent concepts")
        if any(c != UNKNOWN and c not in state["concepts"] for c in candidates):
            raise ValueError("Candidate identities must already exist or be UNKNOWN")
        if not identifier.startswith("hypothesis:") or not provenance:
            raise ValueError("Separate hypothesis identity and provenance required")
        value = dict(
            id=identifier,
            candidates=list(candidates),
            decision=decision,
            provenance=copy.deepcopy(provenance),
            untrusted_evidence=True,
        )
        self.backend.append(dict(kind="hypothesis", value=value), state["head"])

    def export(self):
        return json.dumps(
            self.backend.events(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def restore(self, serialized):
        if self.backend.events():
            raise ValueError("Restore requires an empty backend")
        events = json.loads(serialized)
        checked_events(events)
        head = ""
        for event in events:
            head = self.backend.append(event["payload"], head)
            if head != event["hash"]:
                raise ValueError("Deterministic replay mismatch")
        return head
