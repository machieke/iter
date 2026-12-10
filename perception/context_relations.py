"""Direction-sensitive contextual relation proposals, never independent evidence."""

from __future__ import annotations

import re

import numpy as np

from .atom_lattice import occurrence
from .atomspace import identity

# Narrow, explicit semantic mapping. Unlisted English predicates are unsupported.
# P127 is owned-by (item -> owner), not owns (owner -> possessed).
PREDICATE_MAPPING = {
    "version": 1,
    "provenance": "Wikidata property semantics; Re-DocRED frozen relation identifiers",
    "mappings": {
        "predicate:owns": {
            "wikidata": "P127",
            "subject_role": "possessed",
            "object_role": "owner",
            "domain": "owned entity",
            "range": "owner",
            "direction": "reversed English ownership roles",
        },
        "predicate:kinship": {
            "wikidata": "P3373",
            "subject_role": "person",
            "object_role": "relative",
            "requires_kind": ["brother", "sister"],
            "domain": "person",
            "range": "person",
            "direction": "symmetric siblings only",
        },
    },
    "unmapped_policy": "UNSUPPORTED; no implicit equivalence for visit, say, leak, possessive, or provisional verbs",
}


def bounded_pairs(rows, limit=256, neighborhood=8):
    if not 1 <= limit <= 256 or not 1 <= neighborhood <= 8:
        raise ValueError("Unadmitted pair generation bound")
    if len(rows) > 512:
        raise ValueError("Endpoint proposal bound exceeded")
    ordered = sorted(range(len(rows)), key=lambda i: rows[i]["components"])
    candidates = []
    for position, i in enumerate(ordered):
        a, b = rows[i]["components"][0]
        for j in ordered[max(0, position - neighborhood) : position + neighborhood + 1]:
            c, d = rows[j]["components"][0]
            if i == j or max(a, c) < min(b, d):
                continue
            candidates.append((max(a, c) - min(b, d), i, j))
    return [(i, j) for _, i, j in sorted(candidates)[:limit]], dict(
        generated=len(candidates),
        retained=min(len(candidates), limit),
        limit=limit,
        neighborhood=neighborhood,
        total_possible=len(rows) * (len(rows) - 1),
    )


def relation_rows(message, doc, rows, pairs):
    """Extra pools share the same encoding; empty intervening spans get zeros."""
    auxiliary, lookup = {}, []
    for i, j in pairs:
        a, b = rows[i]["components"][0]
        c, d = rows[j]["components"][0]
        lo, hi = (b, c) if b <= c else (d, a)
        inside = [t for t in doc if lo <= t.idx and t.idx + len(t.text) <= hi]
        verbs = [t for t in inside if t.pos_ in {"VERB", "AUX"}]
        head = verbs[0] if verbs else None
        ids = []
        for parts in (
            [[lo, hi]] if lo < hi and message.content[lo:hi].strip() else None,
            [[head.idx, head.idx + len(head.text)]] if head is not None else None,
        ):
            if parts is None:
                ids.append(None)
            else:
                row = occurrence(message, parts, ["RELATION_POOL"])
                auxiliary[row["id"]] = row
                ids.append(row["id"])
        lookup.append(ids)
    return list(auxiliary.values()), lookup


def features(rows, pairs, lookup, vectors, *, projection=None):
    projection = (
        projection
        if projection is not None
        else np.random.default_rng(10).normal(size=(1024, 64)) / 8
    )
    projected = {
        key: np.asarray(value, dtype=np.float64) @ projection
        for key, value in vectors.items()
    }
    out = []
    for (i, j), (between, head) in zip(pairs, lookup):
        a, b = rows[i], rows[j]
        x, y = projected[a["id"]], projected[b["id"]]
        gap = (b["components"][0][0] - a["components"][0][0]) / 512

        # Role information is parser-derived, not gold types or gold relation labels.
        def flags(row):
            return [
                float(k in row["kinds"])
                for k in ("ENTITY", "NOUN_PHRASE", "PROPN", "PRON")
            ] + [
                float(row.get("dependency") in {"nsubj", "nsubjpass"}),
                float(row.get("dependency") in {"dobj", "obj", "pobj"}),
            ]

        out.append(
            np.concatenate(
                [
                    x,
                    y,
                    x - y,
                    x * y,
                    projected.get(between, np.zeros(64)),
                    projected.get(head, np.zeros(64)),
                    [np.clip(gap, -1, 1), float(gap > 0)],
                    flags(a),
                    flags(b),
                ]
            )
        )
    return np.asarray(out, dtype=np.float64).reshape(len(pairs), 398)


class RelationScorer:
    """Matched positive-only prototypes/ridge; scores are not probabilities."""

    def __init__(self, mode="prototype"):
        if mode not in {"prototype", "linear"}:
            raise ValueError("Unknown relation scorer")
        self.mode = mode

    def fit(self, x, labels):
        self.classes = sorted({label for group in labels for label in group})
        if len(x) != len(labels) or not len(x) or not self.classes:
            raise ValueError("Positive supervised pairs required")
        y = np.array([[float(c in group) for c in self.classes] for group in labels])
        self.mean = np.asarray(x).mean(0)
        self.scale = np.maximum(np.asarray(x).std(0), 0.01)
        z = (x - self.mean) / self.scale
        if self.mode == "prototype":
            w = (y.T @ z) / np.maximum(y.sum(0)[:, None], 1)
            self.weight = (
                w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
            ).T
        else:
            self.weight = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ y)
        return self

    def predict(self, x):
        z = (x - self.mean) / self.scale
        if self.mode == "prototype":
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        scores = z @ self.weight
        best = scores.argmax(1) if len(scores) else []
        return [(self.classes[i], float(scores[j, i])) for j, i in enumerate(best)]

    def save(self, path):
        np.savez(
            path,
            mode=self.mode,
            classes=self.classes,
            mean=self.mean,
            scale=self.scale,
            weight=self.weight,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            scorer = cls(str(data["mode"]))
            scorer.classes = list(map(str, data["classes"]))
            scorer.mean = data["mean"]
            scorer.scale = data["scale"]
            scorer.weight = data["weight"]
        return scorer


def proposal_atoms(message, rows, pairs, predictions, contract):
    if len(pairs) != len(predictions):
        raise ValueError("Predictions must cover declared candidate pairs")
    atoms = []
    for (i, j), (label, score) in zip(pairs, predictions):
        if not re.fullmatch(
            r"P[0-9]+|NONE|UNKNOWN|UNSUPPORTED", label
        ) or not np.isfinite(score):
            raise ValueError("Invalid relation candidate")
        predicate = (
            "predicate:wd:" + label if label.startswith("P") else "predicate:" + label
        )
        expr = [
            "Relation",
            predicate,
            ["Arg", "subject", rows[i]["id"]],
            ["Arg", "object", rows[j]["id"]],
        ]
        key = identity("relation-proposal", message.message_id, expr, contract)
        atoms.append(
            [
                "Proposal",
                key,
                "RELATION_CANDIDATE",
                message.message_id,
                [expr, float(score), contract],
                "UNCALIBRATED_NOT_INDEPENDENT_EVIDENCE",
            ]
        )
        atoms.append(
            [
                "Proposal",
                identity("relation-unknown", key),
                "RELATION_CANDIDATE",
                message.message_id,
                [["Relation", "predicate:UNKNOWN", *expr[2:]], 0.0, contract],
                "UNRESOLVED_ALTERNATIVE",
            ]
        )
    return atoms
