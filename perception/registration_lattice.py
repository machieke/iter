"""Bounded source proposals; registration budgets are separate from interpretation."""

from __future__ import annotations

from collections import defaultdict

from .atom_lattice import occurrence
from .atomspace import identity
from .composition import RoleLattice, components, event_frames

CONTRACT = "registration-v1"
ENTITY = {
    "ENTITY",
    "NOUN_PHRASE",
    "NOUN",
    "PROPN",
    "PRON",
    "ENTITY_VARIANT",
    "ARGUMENT_HEAD",
}


def source_version(message):
    return identity(
        "source-version",
        message.conversation_id,
        message.source_id,
        message.message_id,
        message.timestamp,
        message.content,
    )


def registered_occurrence(message, parts, kinds=(), head=None):
    row = occurrence(message, parts, kinds, head)
    row["legacy_id"] = row["id"]
    row["id"] = identity("occurrence-v12", source_version(message), row["components"])
    return row


class RegistrationLattice(RoleLattice):
    def __init__(
        self, selection="high-recall", budget=256, max_source=32768, all_limit=1024
    ):
        super().__init__("role", budget=64)
        if selection not in {"frozen", "quotas", "union", "high-recall"}:
            raise ValueError("Unknown registration selection")
        if not 1 <= budget <= all_limit <= 1024:
            raise ValueError("Registration cap must be in [1,1024]")
        self.registration_selection, self.registration_budget = selection, budget
        self.max_source, self.all_limit = max_source, all_limit
        self._proposed_cache = None

    def proposals(self, message):
        if len(message.content) > self.max_source:
            raise ValueError(
                "SOURCE_LENGTH_ADMISSION: original source retained in ingress"
            )
        key = source_version(message)
        if self._proposed_cache is not None and self._proposed_cache[0] == key:
            return self._proposed_cache[1]
        doc = self.parse(message)
        found = {}
        attempted = 0

        def add(parts, kinds, head=None):
            nonlocal attempted
            attempted += 1
            row = registered_occurrence(message, parts, kinds, head)
            old = found.setdefault(row["id"], row)
            old["kinds"] = sorted(set(old["kinds"] + row["kinds"]))
            if head is not None:
                old["head"] = head
                old["head_offset"] = doc[head].idx

        for t in doc:
            if t.is_space or t.is_punct:
                continue
            add([[t.idx, t.idx + len(t.text)]], [t.pos_, "TOKEN"], t.i)
        for ent in doc.ents:
            add([[ent.start_char, ent.end_char]], ["ENTITY"], ent.root.i)
        for chunk in doc.noun_chunks:
            add([[chunk.start_char, chunk.end_char]], ["NOUN_PHRASE"], chunk.root.i)
            content = [t for t in chunk if t.pos_ not in {"DET", "PUNCT", "SPACE"}]
            if content:
                add(components(content), ["ENTITY_VARIANT"], chunk.root.i)
            # At most six head-anchored suffixes; no quadratic span enumeration.
            for start in range(max(chunk.start, chunk.root.i - 5), chunk.root.i + 1):
                end = chunk.end
                add(
                    [[doc[start].idx, doc[end - 1].idx + len(doc[end - 1].text)]],
                    ["ENTITY_VARIANT"],
                    chunk.root.i,
                )
        frames, frame_counts = event_frames(doc, limit=64)
        for frame in frames:
            add(frame["trigger_parts"], ["PREDICATE_TRIGGER"], frame["trigger"])
            for _, index in frame["roles"]:
                t = doc[index]
                add([[t.idx, t.idx + len(t.text)]], ["ARGUMENT_HEAD", t.pos_], index)
                subtree = list(t.subtree)
                if 1 < len(subtree) <= 24:
                    add(components(subtree), ["ARGUMENT"], index)
        for sentence in doc.sents:
            add(
                [[sentence.start_char, sentence.end_char]],
                ["PROPOSITION"],
                sentence.root.i,
            )
        for t in doc:
            if t.pos_ == "VERB":
                subtree = list(t.subtree)
                add(components(subtree), ["EVENT", "CLAUSE"], t.i)
        rows = sorted(found.values(), key=lambda r: (r["components"], r["id"]))
        result = (
            doc,
            rows,
            dict(
                generated=len(rows),
                attempted=attempted,
                frames=frame_counts,
                source_characters=len(message.content),
                offset_failures=0,
                generator="bounded-input-only-v1",
            ),
        )
        self._proposed_cache = (key, result)
        return result

    def extract(self, message, mode="hierarchical", aliases=()):
        doc, all_rows, detail = self.proposals(message)
        policy, cap = self.registration_selection, self.registration_budget
        if policy == "frozen":
            # Reuse the exact frozen generator/ranking at its shared 64 cap.
            _, old, _, _ = RoleLattice.extract(self, message, mode, aliases)
            rows = []
            for r in old:
                new = registered_occurrence(
                    message, r["components"], r["kinds"], r["head"]
                )
                if "head_offset" in r:
                    new["head_offset"] = r["head_offset"]
                rows.append(new)
            proposed = rows
        else:
            proposed = [
                r
                for r in all_rows
                if policy == "high-recall"
                or set(r["kinds"]) - {"ENTITY_VARIANT", "TOKEN", "ARGUMENT"}
            ]

            def rank(r):
                k = set(r["kinds"])
                return (
                    0
                    if "ENTITY" in k
                    else 1
                    if "NOUN_PHRASE" in k
                    else 2
                    if k & {"ARGUMENT_HEAD", "PREDICATE_TRIGGER", "PROPN", "PRON"}
                    else 3
                    if k & {"ENTITY_VARIANT", "NOUN"}
                    else 4,
                    r["components"],
                    r["id"],
                )

            if policy == "quotas":
                buckets = defaultdict(list)
                for r in sorted(proposed, key=rank):
                    k = set(r["kinds"])
                    bucket = (
                        "entity"
                        if k & ENTITY
                        else "roles"
                        if k & {"ARGUMENT", "PREDICATE_TRIGGER"}
                        else "structure"
                    )
                    buckets[bucket].append(r)
                rows = []
                while any(buckets.values()) and len(rows) < cap:
                    for category in ("entity", "entity", "roles", "structure"):
                        if buckets[category] and len(rows) < cap:
                            rows.append(buckets[category].pop(0))
            else:
                rows = sorted(proposed, key=rank)[:cap]
        rows = sorted(rows[:cap], key=lambda r: (r["components"], r["id"]))
        return (
            doc,
            rows,
            [],
            dict(
                detail,
                proposed=len(proposed),
                retained=len(rows),
                omitted=max(0, len(proposed) - len(rows)),
                policy=policy,
                cap=cap,
                generated_atoms_separate=True,
                source_policy="Reject oversize source; never truncate silently",
            ),
        )
