"""Bounded per-anchor directed neighborhoods with deterministic resumable order."""

from __future__ import annotations
import time
import numpy as np
from .atomspace import identity
from .registration_lattice import ENTITY
from .registration_relations import relation_candidates

CONTRACT = "typed-neighborhood-v1"
POLICIES = [
    "ranked",
    "local",
    "lexical",
    "semantic",
    "hybrid",
    "global",
    "random",
    "lazy",
]


def neighbors(
    doc,
    rows,
    anchor,
    *,
    vectors=None,
    unary=None,
    policy="lazy",
    fanout=16,
    scan_limit=512,
):
    vectors = vectors or {}
    unary = unary or {}
    a = next(r for r in rows if r["id"] == anchor)

    def sent(r):
        head = r.get("head")
        if head is not None:
            return doc[head].sent.start
        span = doc.char_span(*r["components"][0], alignment_mode="expand")
        return span.root.sent.start if span is not None else -1

    sa = sent(a)
    candidates = []
    for b in rows[:scan_limit]:
        if a["id"] == b["id"] or not set(b["kinds"]) & ENTITY:
            continue
        if any(
            max(x, u) < min(y, v)
            for x, y in a["components"]
            for u, v in b["components"]
        ):
            continue
        sb = sent(b)
        distance = abs(a["components"][0][0] - b["components"][0][0])
        lexical = float(a["surface"].casefold() == b["surface"].casefold())
        local = float(sa == sb)
        context = (
            float(
                np.asarray(vectors[a["id"]], dtype=np.float64)
                @ np.asarray(vectors[b["id"]], dtype=np.float64)
            )
            if a["id"] in vectors and b["id"] in vectors
            else 0.0
        )
        evidence = local + 0.5 * float("ARGUMENT_HEAD" in b["kinds"])
        score = {
            "local": local - distance / 100000,
            "lexical": 3 * lexical + local - distance / 100000,
            "semantic": context,
            "hybrid": context + local + 0.25 * unary.get(b["id"], 0),
            "global": unary.get(a["id"], 0)
            + unary.get(b["id"], 0)
            + 0.5 * context
            + 0.2 * local,
            "random": int(
                identity("random-pair", 13, a["id"], b["id"]).split(":")[-1][:12], 16
            )
            / 16**12,
            "lazy": unary.get(b["id"], 0)
            + 0.5 * context
            + 0.5 * evidence
            + 0.25 * lexical
            - distance / 100000,
        }.get(policy, local)
        candidates.append(
            (
                score,
                b["id"],
                [
                    "LOCAL" if local else "CROSS_SENTENCE",
                    "LEXICAL" if lexical else "DISTINCT_SURFACE",
                    "CONTEXTUAL"
                    if a["id"] in vectors and b["id"] in vectors
                    else "SYMBOLIC",
                ],
            )
        )
    candidates.sort(key=lambda t: (-t[0], t[1]))
    return [
        (anchor, b, channels, float(score))
        for score, b, channels in candidates[:fanout]
    ], dict(
        scanned=min(len(rows), scan_limit),
        eligible=len(candidates),
        fanout=fanout,
        policy=policy,
    )


def candidates(
    doc, registered, active, *, vectors=None, unary=None, policy="lazy", limit=256
):
    if policy not in POLICIES or limit not in {64, 128, 256, 512}:
        raise ValueError("Unadmitted neighborhood cell")
    started = time.perf_counter()
    vectors = vectors or {}
    unary = unary or {}
    byid = {r["id"]: r for r in registered}
    active = [x for x in active if x in byid and set(byid[x]["kinds"]) & ENTITY]
    if policy == "ranked":
        # Frozen C12 cap256; cap512 extends the same ordered ranked generator in two pages.

        if limit <= 256:
            pairs, counts = relation_candidates(
                doc, registered, "ranked", vectors, limit=limit
            )
        else:
            first, counts = relation_candidates(
                doc, registered, "ranked", vectors, limit=256
            )
            ids = list(dict.fromkeys(x for a, b, _ in first for x in [a, b]))
            rows = [byid[x] for x in ids]
            # bounded_pairs itself caps256, so additional pairs use the same endpoint universe.
            allpairs = [
                (a["id"], b["id"], ["RANKED_EXTENSION"])
                for a in rows
                for b in rows
                if a["id"] != b["id"]
                and not any(
                    max(x, u) < min(y, v)
                    for x, y in a["components"]
                    for u, v in b["components"]
                )
            ]
            unique = {}
            for a, b, c in [*first, *allpairs]:
                unique.setdefault((a, b), (a, b, c))
            pairs = list(unique.values())[:limit]
        return pairs, dict(
            **counts,
            seconds=time.perf_counter() - started,
            scanned=len(registered),
            contract=CONTRACT,
        )
    queues = []
    scans = 0
    for anchor in active:
        q, detail = neighbors(
            doc,
            registered,
            anchor,
            vectors=vectors,
            unary=unary,
            policy=policy,
            fanout=16,
        )
        queues.append(q)
        scans += detail["scanned"]
    if policy in {"global", "random"}:
        ordered = sorted(
            [p for q in queues for p in q], key=lambda p: (-p[3], p[0], p[1])
        )
    else:
        # Round-robin is the production frontier order: each activated atom gets a turn.
        ordered = [q[k] for k in range(16) for q in queues if k < len(q)]
    unique = {}
    duplicate = 0
    for a, b, channels, score in ordered:
        if (a, b) in unique:
            duplicate += 1
        else:
            unique[a, b] = (a, b, channels)
        if len(unique) >= limit:
            break
    return list(unique.values()), dict(
        policy=policy,
        limit=limit,
        retained=len(unique),
        scanned=scans,
        expanded=len(ordered),
        duplicates=duplicate,
        activated=len(active),
        seconds=time.perf_counter() - started,
        contract=CONTRACT,
    )
