"""Structural existence and trigger/role features; scores never assert facts."""

from __future__ import annotations

import numpy as np

from .atom_lattice import occurrence
from .atomspace import identity
from .composition import event_frames
from .context_relations import features
from .contextual import ContextPipeline

WIDTHS = {"simple": 256, "frozen": 398, "trigger": 480}
ROLE_FLAGS = ("agent", "patient", "participant", "owner", "possessed", "other")


def pair_evidence(message, doc, rows, pairs):
    frames, _ = event_frames(doc)
    heads = []
    for r in rows:
        span = doc.char_span(*r["components"][0], alignment_mode="expand")
        heads.append(span.root.i if span else None)
    result = []
    for i, j in pairs:
        a, b = heads[i], heads[j]
        matches = [
            f
            for f in frames
            if a in {t for _, t in f["roles"]} and b in {t for _, t in f["roles"]}
        ]
        if a is None or b is None:
            state = "ABSTAIN"
        elif a == b:
            state = "NONE"
        elif matches:
            state = "UNKNOWN"
        else:
            state = "ABSTAIN"
        f = matches[0] if matches else None
        t = doc[f["trigger"]] if f else None
        result.append(
            dict(
                state=state,
                trigger=occurrence(message, [[t.idx, t.idx + len(t.text)]])["id"]
                if t is not None
                else None,
                roles_a=[r for r, k in f["roles"] if k == a] if f else [],
                roles_b=[r for r, k in f["roles"] if k == b] if f else [],
                scope=ContextPipeline(None)._scope(message, t, {}, "UNKNOWN")[1:]
                if t is not None
                else ["UNKNOWN"] * 5,
                evidence="Observed shared parser frame"
                if f
                else "No admitted shared frame; missing annotation is not negative evidence",
            )
        )
    return result


def event_features(message, doc, spec, vectors, kind="trigger"):
    if kind not in WIDTHS:
        raise ValueError("Unknown event feature contract")
    old = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
    if kind == "frozen":
        return old
    if kind == "simple":
        return old[:, :256]
    evidence = pair_evidence(message, doc, spec["rows"], spec["pairs"])
    projection = np.random.default_rng(10).normal(size=(1024, 64)) / 8
    pools = {
        k: np.asarray(v, dtype=np.float64) @ projection
        for k, v in vectors.items()
        if k in {e["trigger"] for e in evidence}
    }
    extra = []
    for e in evidence:
        flags = []
        for side in ("roles_a", "roles_b"):
            flags.extend(
                float(r in e[side])
                if r != "other"
                else float(any(v not in ROLE_FLAGS[:-1] for v in e[side]))
                for r in ROLE_FLAGS
            )
        scope = e["scope"]
        flags.extend(
            [
                float(scope[0] == "NEGATIVE"),
                float(scope[1] == "POSSIBLE"),
                float(scope[1] == "QUESTION"),
                float(scope[3] == "REPORTED"),
                float(scope[4] == "QUOTED"),
                float(e["trigger"] in pools),
            ]
        )
        extra.append(np.concatenate([pools.get(e["trigger"], np.zeros(64)), flags]))
    return np.concatenate([old, np.asarray(extra).reshape(len(old), 82)], axis=1)


def existence_atoms(message, rows, pairs, evidence):
    if len(pairs) != len(evidence):
        raise ValueError("Existence evidence must match candidates")
    return [
        [
            "Proposal",
            identity("existence-v1", message.message_id, rows[i]["id"], rows[j]["id"]),
            "RELATION_EXISTENCE",
            message.message_id,
            [rows[i]["id"], rows[j]["id"], e["state"], e["trigger"] or "UNKNOWN"],
            "STRUCTURAL_NOT_CALIBRATED_NOT_SUPPORT",
        ]
        for (i, j), e in zip(pairs, evidence)
    ]
