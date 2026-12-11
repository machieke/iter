"""Complementary bounded ordered relation candidates, without factual assertion."""

from __future__ import annotations

from collections import defaultdict

from .composition import event_frames
from .context_relations import bounded_pairs
from .registration_lattice import ENTITY

CANDIDATE_CONTRACT = "complementary-v3-shared64-nonoverlap"


def relation_candidates(doc, rows, policy="union", vectors=None, limit=256):
    if (
        policy not in {"ranked", "local", "cross-sentence", "semantic", "union"}
        or not 1 <= limit <= 256
    ):
        raise ValueError("Unadmitted relation policy or cap")
    vectors = vectors or {}
    entities = [r for r in rows if set(r["kinds"]) & ENTITY]
    entities.sort(key=lambda r: (r["components"], r["id"]))
    heads = {}
    for r in entities:
        span = doc.char_span(*r["components"][0], alignment_mode="expand")
        heads[r["id"]] = span.root.i if span else None
    channels = {k: [] for k in ("ranked", "local", "cross-sentence", "semantic")}
    scores = {
        "ENTITY": 8,
        "KNOWLEDGE_ALIAS": 7,
        "NOUN_PHRASE": 6,
        "PROPN": 5,
        "NOUN": 4,
        "PRON": 4,
        "VERB": 5,
        "EVENT": 3,
        "PROPOSITION": 2,
    }
    # Preserve the frozen shared-64 ranker's structural filter; nested copies
    # must not consume the relation quota as self-overlap pseudo-relations.
    original = [r for r in rows if set(r["kinds"]) & (set(scores) | {"AUX", "ADJ"})]
    ranked = sorted(
        original,
        key=lambda r: (
            -max(scores.get(k, 1) for k in r["kinds"]),
            r["components"],
            r["id"],
        ),
    )[:64]
    endpoints = [r for r in ranked if set(r["kinds"]) & ENTITY]
    pairs, _ = bounded_pairs(endpoints, limit=limit)
    channels["ranked"] = [(endpoints[i]["id"], endpoints[j]["id"]) for i, j in pairs]
    for frame in event_frames(doc)[0]:
        role_heads = {h for _, h in frame["roles"]}
        eligible = [r for r in entities if heads[r["id"]] in role_heads][:16]
        channels["local"] += [
            (a["id"], b["id"])
            for a in eligible
            for b in eligible
            if a["id"] != b["id"] and heads[a["id"]] != heads[b["id"]]
        ]
    # Linear bounded neighbor proposals plus lexical retrieval across sentence boundaries.
    seen = defaultdict(list)
    for a in entities:
        h = heads[a["id"]]
        sentence = doc[h].sent.start if h is not None else -1
        lexical = a["surface"].casefold()
        antecedents = seen[lexical][-8:]
        for b, old_sentence in antecedents:
            if sentence != old_sentence:
                channels["cross-sentence"] += [(a["id"], b), (b, a["id"])]
                # A repeated referent links its neighboring context to the earlier occurrence.
                near = [
                    r
                    for r in entities
                    if heads[r["id"]] is not None
                    and doc[heads[r["id"]]].sent.start == sentence
                ][:8]
                channels["cross-sentence"] += [
                    (b, r["id"]) for r in near if b != r["id"]
                ]
        seen[lexical].append((a["id"], sentence))
    if vectors:
        import numpy as np

        available = [r for r in entities if r["id"] in vectors][:512]
        for a in available:
            candidates = [b for b in available if b["id"] != a["id"]]
            candidates.sort(
                key=lambda b: (
                    -float(
                        np.asarray(vectors[a["id"]], dtype=np.float64)
                        @ np.asarray(vectors[b["id"]], dtype=np.float64)
                    ),
                    b["id"],
                )
            )
            channels["semantic"] += [(a["id"], b["id"]) for b in candidates[:8]]
    for name, pairs in channels.items():
        channels[name] = list(dict.fromkeys(pairs))
    provenance = defaultdict(list)
    for name, pairs in channels.items():
        for pair in pairs:
            provenance[pair].append(name)
    selected = []
    if policy == "union":
        quotas = {"ranked": 96, "local": 64, "cross-sentence": 64, "semantic": 32}
        for name, quota in quotas.items():
            for pair in channels[name][:quota]:
                if pair not in selected:
                    selected.append(pair)
        for name in quotas:
            for pair in channels[name]:
                if len(selected) >= limit:
                    break
                if pair not in selected:
                    selected.append(pair)
    else:
        selected = channels[policy][:limit]
    return [(a, b, provenance[a, b]) for a, b in selected[:limit]], dict(
        policy=policy,
        limit=limit,
        retained=min(len(selected), limit),
        channels={k: len(v) for k, v in channels.items()},
        endpoint_occurrences=len(entities),
        semantic_available=bool(vectors),
        interpretation="Candidate hypotheses only; missing annotations are not certified negatives",
        candidate_contract=CANDIDATE_CONTRACT,
    )
