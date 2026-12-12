"""Bounded typed selection over immutable registered occurrences; scores are not truth."""

from __future__ import annotations

import hashlib
import itertools
import time
from pathlib import Path
import numpy as np
from .atomspace import identity
from .composition import event_frames
from .registration_lattice import ENTITY

CONTRACT = "typed-selection-v1"
KINDS = [
    "ENTITY",
    "NOUN_PHRASE",
    "ENTITY_VARIANT",
    "PROPN",
    "NOUN",
    "PRON",
    "ARGUMENT_HEAD",
    "ARGUMENT",
    "PREDICATE_TRIGGER",
    "EVENT",
    "PROPOSITION",
    "CLAUSE",
    "VERB",
    "ADJ",
    "TOKEN",
]
FEATURE_WIDTH = len(KINDS) + 15 + 16
METHODS = ["syntax", "independent", "greedy", "beam", "joint", "none"]


def features(doc, rows, vectors=None, contextual=False):
    vectors = vectors or {}
    result = []
    for r in rows:
        tokens = [
            t
            for t in doc
            if any(a <= t.idx and t.idx + len(t.text) <= b for a, b in r["components"])
        ]
        head = (
            doc[r["head"]]
            if r.get("head") is not None
            else (tokens[-1] if tokens else None)
        )
        k = set(r["kinds"])
        parts = r["components"]
        text = r["surface"]
        flags = [float(x in k) for x in KINDS]
        flags += [
            min(len(tokens), 16) / 16,
            min(len(text), 128) / 128,
            len(parts) > 1,
            bool(tokens and tokens[0].pos_ == "DET"),
            bool(tokens and tokens[-1].pos_ in {"PROPN", "NOUN", "PRON"}),
            bool(tokens and all(t.pos_ == "PROPN" for t in tokens)),
            bool(text[:1].isupper()),
            any(t.pos_ == "PUNCT" for t in tokens),
            any(t.pos_ == "VERB" for t in tokens),
            bool(
                head is not None
                and head.dep_ in {"nsubj", "nsubjpass", "dobj", "pobj", "obj", "attr"}
            ),
            bool(head is not None and head.ent_type_),
            bool(head is not None and head.dep_ == "compound"),
            bool(head is not None and head.pos_ in {"PRON", "PROPN"}),
            bool(k & ENTITY),
            float(contextual and r["id"] in vectors),
        ]
        projection = np.zeros(16)
        if contextual and r["id"] in vectors:
            # Fixed contract-independent block means; no fitted rotation or transfer map.
            projection = (
                np.asarray(vectors[r["id"]], dtype=np.float64).reshape(16, 64).mean(1)
                * 32
            )
        result.append([*flags, *projection])
    return np.asarray(result, dtype=np.float64).reshape(len(rows), FEATURE_WIDTH)


def syntax_scores(rows, x):
    return np.asarray(
        [
            2.0 * ("ENTITY" in r["kinds"])
            + 1.2 * ("PROPN" in r["kinds"])
            + 0.8 * ("NOUN_PHRASE" in r["kinds"])
            + 0.65 * ("PRON" in r["kinds"])
            + 0.5 * ("ARGUMENT_HEAD" in r["kinds"])
            + 0.7 * ("PREDICATE_TRIGGER" in r["kinds"])
            - 0.4 * x[i, len(KINDS) + 3]
            - 0.3 * ("CLAUSE" in r["kinds"])
            for i, r in enumerate(rows)
        ]
    )


class MentionRanker:
    def __init__(self, mean, scale, weight, contextual=False, seed=0):
        self.mean, self.scale, self.weight = map(np.asarray, (mean, scale, weight))
        self.contextual, self.seed = bool(contextual), int(seed)
        self.contract = identity(
            CONTRACT,
            self.contextual,
            self.seed,
            hashlib.sha256(
                b"".join(
                    a.astype("<f8").tobytes()
                    for a in (self.mean, self.scale, self.weight)
                )
            ).hexdigest(),
        )

    @classmethod
    def fit(cls, x, y, groups, contextual=False, seed=0):
        # Equal source-resampled supervision for every solver, regularized least squares.
        names = sorted(set(groups))
        rng = np.random.default_rng(seed)
        weights = dict(
            zip(names, rng.multinomial(len(names), np.ones(len(names)) / len(names)))
        )
        w = np.asarray([weights[g] for g in groups], dtype=float)
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 0.05)
        z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
        positive = max(1, float((w * y).sum()))
        negative = max(1, float((w * (1 - y)).sum()))
        w *= np.where(y > 0, negative / positive, 1)
        ridge = np.eye(z.shape[1]) * 10
        ridge[0, 0] = 1e-6
        beta = np.linalg.solve(z.T @ (w[:, None] * z) + ridge, z.T @ (w * (2 * y - 1)))
        return cls(mean, scale, beta, contextual, seed)

    def predict(self, x):
        return (
            np.column_stack([np.ones(len(x)), (x - self.mean) / self.scale])
            @ self.weight
        )

    def save(self, path):
        np.savez_compressed(
            path,
            mean=self.mean,
            scale=self.scale,
            weight=self.weight,
            contextual=self.contextual,
            seed=self.seed,
        )

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as a:
            return cls(
                a["mean"],
                a["scale"],
                a["weight"],
                bool(a["contextual"]),
                int(a["seed"]),
            )


def compatibility(a, b):
    pa, pb = a["components"], b["components"]
    ka, kb = set(a["kinds"]), set(b["kinds"])
    if pa == pb:
        return "DUPLICATE", -2.0
    overlap = any(max(x, u) < min(y, v) for x, y in pa for u, v in pb)
    if not overlap:
        if a.get("head") is not None and a.get("head") == b.get("head"):
            return "SHARED_ARGUMENT", 0.1
        return "UNRELATED", 0.0
    structural = {"EVENT", "PROPOSITION", "CLAUSE", "PREDICATE_TRIGGER"}
    if (ka & structural and kb & (ENTITY | {"ARGUMENT"})) or (
        kb & structural and ka & (ENTITY | {"ARGUMENT"})
    ):
        return "COMPOSITIONAL_CONTAINMENT", 0.2
    if ka & ENTITY and kb & ENTITY:
        return "SAME_ROLE_OVERLAP", -0.75
    return "CONTAINMENT", 0.0


def typed_graph(doc, rows, max_degree=8):
    order = sorted(
        range(len(rows)), key=lambda i: (rows[i]["components"], rows[i]["id"])
    )
    edges = {}
    heads = {}
    for i, r in enumerate(rows):
        if r.get("head") is not None:
            heads.setdefault(r["head"], []).append(i)
    for pos, i in enumerate(order):
        near = (
            order[max(0, pos - max_degree) : pos]
            + order[pos + 1 : pos + max_degree + 1]
        )
        for j in near:
            a, b = sorted((i, j))
            kind, w = compatibility(rows[a], rows[b])
            edges[a, b] = (kind, w)
    for frame in event_frames(doc, limit=32)[0]:
        for ti in heads.get(frame["trigger"], [])[:2]:
            for _, head in frame["roles"][:8]:
                for ai in heads.get(head, [])[:2]:
                    if ti != ai:
                        edges[tuple(sorted((ti, ai)))] = ("PREDICATE_ARGUMENT", 0.3)
    matrix = np.zeros((len(rows), len(rows)), dtype=np.float64)
    records = []
    for (a, b), (kind, w) in sorted(edges.items()):
        matrix[a, b] = matrix[b, a] = w
        records.append([a, b, kind, w])
    return matrix, records


def objective(selected, unary, matrix):
    ids = list(selected)
    return float(unary[ids].sum() + matrix[np.ix_(ids, ids)].sum() / 2) if ids else 0.0


def optimize(unary, matrix, budget, method="joint", width=8, iterations=3):
    started = time.perf_counter()
    n = len(unary)
    k = min(budget, n)
    expansions = 0
    order = sorted(range(n), key=lambda i: (-unary[i], i))
    if method in {"independent", "syntax", "none"}:
        selected = order if method == "none" else order[:k]
    elif method == "exact":
        if n > 18:
            raise ValueError("Exact selection limited to 18 nodes")
        choices = itertools.combinations(range(n), k)
        best = None
        for candidate in choices:
            expansions += 1
            entry = (objective(candidate, unary, matrix), tuple(-i for i in candidate))
            if best is None or entry > best[0]:
                best = (entry, list(candidate))
        selected = best[1] if best else []
    elif method == "beam":
        pool = order[: min(n, max(64, k + 16))]
        beam = [(0.0, ())]
        for position, i in enumerate(pool):
            next_states = []
            remaining = len(pool) - position - 1
            for value, chosen in beam:
                if len(chosen) + remaining >= k:
                    next_states.append((value, chosen))
                if len(chosen) < k:
                    next_states.append(
                        (
                            value + float(unary[i] + matrix[i, list(chosen)].sum()),
                            chosen + (i,),
                        )
                    )
                    expansions += 1
            beam = sorted(next_states, key=lambda x: (-x[0], x[1]))[:width]
        selected = list(beam[0][1]) if beam else []
    else:
        selected = []
        remaining = set(range(n))
        gains = np.array(unary, copy=True)
        for _ in range(k):
            i = min(remaining, key=lambda j: (-gains[j], j))
            selected.append(i)
            remaining.remove(i)
            gains += matrix[:, i]
            expansions += len(remaining) + 1
        if method == "joint":
            for _ in range(iterations):
                changed = False
                for out in sorted(selected, key=lambda j: unary[j])[:16]:
                    others = [j for j in selected if j != out]
                    old = unary[out] + matrix[out, others].sum()
                    options = sorted(remaining, key=lambda j: -unary[j])[:32]
                    if not options:
                        continue
                    inn = max(
                        options, key=lambda j: (unary[j] + matrix[j, others].sum(), -j)
                    )
                    expansions += len(options)
                    if unary[inn] + matrix[inn, others].sum() > old + 1e-12:
                        selected.remove(out)
                        selected.append(inn)
                        remaining.remove(inn)
                        remaining.add(out)
                        changed = True
                if not changed:
                    break
    return sorted(selected), dict(
        objective=objective(selected, unary, matrix),
        expansions=expansions,
        seconds=time.perf_counter() - started,
        method=method,
        budget=budget,
        selected=len(selected),
        pool_pruned=max(0, n - max(64, k + 16)) if method == "beam" else 0,
        iterations_limit=iterations,
        convergence="bounded heuristic"
        if method in {"beam", "joint", "greedy"}
        else "exact ordering/enumeration",
    )


def select(
    doc,
    rows,
    *,
    ranker=None,
    vectors=None,
    method="syntax",
    budget=64,
    factor=0.25,
    prior=None,
):
    if method not in METHODS or budget not in {32, 64, 128, 512}:
        raise ValueError("Unadmitted selection cell")
    x = features(doc, rows, vectors, ranker.contextual if ranker else False)
    unary = (
        ranker.predict(x) if ranker and method != "syntax" else syntax_scores(rows, x)
    )
    if prior:
        unary = unary + np.asarray(
            [max(-1, min(1, float(prior.get(r["id"], 0)))) for r in rows]
        )
    matrix, edges = typed_graph(doc, rows)
    chosen, receipt = optimize(unary, matrix * factor, budget, method)
    receipt.update(
        contract=ranker.contract if ranker else CONTRACT + "-syntax",
        factor=factor,
        registered=len(rows),
        edges=len(edges),
        nonneutral_edges=sum(e[3] != 0 for e in edges),
        score_is_probability=False,
    )
    return [rows[i]["id"] for i in chosen], unary, edges, receipt
