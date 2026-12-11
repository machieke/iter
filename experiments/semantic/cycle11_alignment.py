"""Exact-contract source-only contextual atom and relation transfer pilots."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from perception.context_relations import features, RelationScorer
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle11_common import cohort, interval, ROOT
from .cycle10_relations import load, targets


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_maps(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or not len(x):
        raise ValueError("Exact paired widths required")
    d = x.shape[1]
    mx = x.mean(0)
    my = y.mean(0)
    a = x - mx
    b = y - my
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    ridge = np.linalg.solve(a.T @ a + np.eye(d), a.T @ b)
    # Frozen spectral conditioning, trained on source covariance only.
    values, basis = np.linalg.eigh(a.T @ a / len(a))
    keep = np.argsort(values)[-min(128, d) :]
    condition = (basis[:, keep] / np.sqrt(np.maximum(values[keep], 1e-4))) @ basis[
        :, keep
    ].T
    au = a @ condition
    su, _, sv = np.linalg.svd(au.T @ b, full_matrices=False)
    order = np.random.default_rng(11).permutation(len(b))
    pu, _, pv = np.linalg.svd(a.T @ b[order], full_matrices=False)
    random, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(d, d)))
    return dict(
        identity=(np.zeros(d), np.zeros(d), np.eye(d)),
        procrustes=(mx, my, u @ vt),
        ridge=(mx, my, ridge),
        spectral=(mx, my, condition @ su @ sv),
        shuffled=(mx, my, pu @ pv),
        random=(np.zeros(d), np.zeros(d), random),
    )


def training_arrays(cache):
    extractor = LatticeExtractor()
    atom_x = []
    atom_y = []
    relation_x = []
    relation_y = []
    positive_x = []
    positive_y = []
    positive_labels = []
    atom_keys, relation_keys = set(), set()
    for i, row in enumerate(cohort("train")):
        if json.loads((Path(cache) / (str(i) + ".json")).read_text()).get("failure"):
            continue
        record, x, doc = load(i, row, cache, extractor)
        with np.load(Path(cache) / (str(i) + ".npz"), allow_pickle=False) as arrays:
            y = {r["id"]: v for r, v in zip(record["rows"], arrays["mxbai"])}
        for r in record["specs"]["ranked"]["rows"]:
            key = (row["id"], r["id"])
            if key in atom_keys:
                raise ValueError("Duplicated atom observation")
            atom_keys.add(key)
            atom_x.append(x[r["id"]])
            atom_y.append(y[r["id"]])
        spec = record["specs"]["gold"]
        for left, right in spec["pairs"]:
            key = (row["id"], spec["rows"][left]["id"], spec["rows"][right]["id"])
            if key in relation_keys:
                raise ValueError("Duplicated ordered relation observation")
            relation_keys.add(key)
        fx = features(spec["rows"], spec["pairs"], spec["lookup"], x)
        fy = features(spec["rows"], spec["pairs"], spec["lookup"], y)
        relation_x.extend(fx)
        relation_y.extend(fy)
        labels, _, _ = targets(spec, row["labels"], True)
        for a, b, label in zip(fx, fy, labels):
            if label:
                positive_x.append(a)
                positive_y.append(b)
                positive_labels.append(label)
    return dict(
        atom=(np.asarray(atom_x), np.asarray(atom_y)),
        relation=(np.asarray(relation_x), np.asarray(relation_y)),
    ), (positive_x, positive_y, positive_labels)


def fit(cache, output, n, direction="bge-to-mxbai"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    pairs, positive = training_arrays(cache)
    if direction == "mxbai-to-bge":
        pairs = {k: (y, x) for k, (x, y) in pairs.items()}
        positive = (positive[1], positive[0], positive[2])
    records = {}
    for space, (x, y) in pairs.items():
        if len(x) < n:
            records[space] = dict(
                status="BLOCKED_INSUFFICIENT_PAIRS", requested=n, available=len(x)
            )
            continue
        start = time.perf_counter()
        maps = fit_maps(x[:n], y[:n])
        a = np.asarray(x[:n], dtype=np.float64)
        a -= a.mean(0)
        singular = np.linalg.svd(a, compute_uv=False)
        tolerance = singular[0] * max(a.shape) * np.finfo(float).eps
        rank = int(np.sum(singular > tolerance))
        paths = {}
        for name, (mx, my, w) in maps.items():
            path = output / (space + "-" + name + ".npz")
            np.savez_compressed(path, source_mean=mx, target_mean=my, weight=w)
            paths[name] = dict(path=path.name, sha256=sha(path))
        records[space] = dict(
            status="COMPLETED",
            requested=n,
            used=n,
            available=len(x),
            width=x.shape[1],
            seconds=time.perf_counter() - start,
            maps=paths,
            centered_source_rank=rank,
            centered_source_condition=float(singular[0] / singular[rank - 1])
            if rank
            else None,
            rank_tolerance=float(tolerance),
            affine_offsets={
                k: dict(
                    source_l2=float(np.linalg.norm(v[0])),
                    target_l2=float(np.linalg.norm(v[1])),
                )
                for k, v in maps.items()
            },
        )
    for name, x in [("source", positive[0]), ("target", positive[1])]:
        RelationScorer("prototype").fit(np.asarray(x), positive[2]).save(
            output / ("relation-" + name + "-prototype.npz")
        )
    summary = dict(
        pairs=n,
        direction=direction,
        seed=11,
        spaces=records,
        seconds=time.perf_counter() - began,
        contracts=json.loads((Path(cache) / "summary.json").read_text())["contracts"],
        concept_space="UNAVAILABLE: no independent persistent concept identity labels; no entity map silently reused",
        training_corpus_sha256=sha(ROOT / "component-corpus.json"),
        training_failures=json.loads((Path(cache) / "summary.json").read_text()).get(
            "failed_documents", []
        ),
        neural_forwards=0,
        score_precision="float64",
    )
    save(output / "fits.json", summary)
    print(json.dumps(summary))


def apply(path, x):
    with np.load(path, allow_pickle=False) as a:
        return (x - a["source_mean"]) @ a["weight"] + a["target_mean"]


def rankings(scores, positive):
    order = np.argsort(-scores, axis=1, kind="stable")
    rr = []
    recall = []
    for ranked, labels in zip(order, positive):
        rank = next((i + 1 for i, c in enumerate(ranked) if c in labels), None)
        rr.append(1 / rank if rank else 0)
        recall.append(int(rank is not None and rank <= 8))
    return np.asarray(rr), np.asarray(recall)


def evaluate(split, cache, fits, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fits = Path(fits)
    lock = json.loads((fits / "fits.json").read_text())
    if (
        lock["contracts"]
        != json.loads((Path(cache) / "summary.json").read_text())["contracts"]
    ):
        raise ValueError("Alignment contracts incompatible")
    extractor = LatticeExtractor()
    failed_inputs = [
        dict(id=row["id"], failure=header["failure"])
        for i, row in enumerate(cohort(split))
        if (header := json.loads((Path(cache) / (str(i) + ".json")).read_text())).get(
            "failure"
        )
    ]
    if failed_inputs:
        save(
            output / "results.json",
            dict(
                status="BLOCKED_MISSING_INPUT",
                failed_inputs=failed_inputs,
                requested_documents=len(cohort(split)),
                fit_pairs=lock["pairs"],
                direction=lock.get("direction"),
                results={},
                contrasts={},
                reason="Exact matched gallery/query population cannot be encoded; no successful-only primary transfer score",
            ),
        )
        return
    gallery = []
    gkeys = []
    queries = []
    native = []
    positives = []
    groups = []
    relation_queries = []
    relation_native = []
    relation_labels = []
    relation_groups = []
    for i, row in enumerate(cohort(split)):
        header = json.loads((Path(cache) / (str(i) + ".json")).read_text())
        if header.get("failure"):
            raise ValueError(
                "BLOCKED_MISSING_INPUT: " + row["id"] + ": " + header["failure"]
            )
        record, x, _ = load(i, row, cache, extractor)
        with np.load(Path(cache) / (str(i) + ".npz"), allow_pickle=False) as a:
            y = {r["id"]: v for r, v in zip(record["rows"], a["mxbai"])}
        if lock.get("direction") == "mxbai-to-bge":
            x, y = y, x
        # One gold representative per entity, query later independently annotated mentions.
        seen = set()
        for m in sorted(record["mentions"], key=lambda m: m["components"]):
            key = (row["id"], m["entity"])
            if key not in seen:
                seen.add(key)
                gallery.append(y[m["id"]])
                gkeys.append(key)
            else:
                queries.append(x[m["id"]])
                native.append(y[m["id"]])
                positives.append(key)
                groups.append(row["id"])
        spec = record["specs"]["gold"]
        fx = features(spec["rows"], spec["pairs"], spec["lookup"], x)
        fy = features(spec["rows"], spec["pairs"], spec["lookup"], y)
        labels, _, _ = targets(spec, row["labels"], True)
        for a, b, label in zip(fx, fy, labels):
            if label:
                relation_queries.append(a)
                relation_native.append(b)
                relation_labels.append(label)
                relation_groups.append(row["id"])
    results = {}
    per_group = {}
    positive = [{gkeys.index(k)} for k in positives]
    gallery = normalize(np.asarray(gallery, dtype=np.float64))
    atom_x = np.asarray(queries, dtype=np.float64)
    atom_y = np.asarray(native, dtype=np.float64)
    target = RelationScorer.load(fits / "relation-target-prototype.npz")
    source = RelationScorer.load(fits / "relation-source-prototype.npz")
    relation_positive = [
        {target.classes.index(label) for label in labs if label in target.classes}
        for labs in relation_labels
    ]

    def rel_score(values, scorer):
        return normalize((values - scorer.mean) / scorer.scale) @ scorer.weight

    def record(space, name, scores, positive, source_groups):
        rr, recall = rankings(scores, positive)
        key = space + "-" + name
        per_group[key] = {
            g: float(np.mean(rr[np.array(source_groups) == g]))
            for g in sorted(set(source_groups))
        }
        results[key] = dict(
            queries=len(rr),
            candidate_count=scores.shape[1],
            mrr=float(rr.mean()),
            recall_at_8=float(recall.mean()),
            groups=len(per_group[key]),
            target_query_forwards=0
            if name != "target-native"
            else "separately cached native control, see encoder receipts",
        )

    record("atom", "target-native", normalize(atom_y) @ gallery.T, positive, groups)
    record(
        "relation",
        "target-native",
        rel_score(np.asarray(relation_native), target),
        relation_positive,
        relation_groups,
    )
    record(
        "relation",
        "source-native",
        rel_score(np.asarray(relation_queries), source),
        relation_positive,
        relation_groups,
    )
    for space in ("atom", "relation"):
        if lock["spaces"][space]["status"] != "COMPLETED":
            continue
        for name, meta in lock["spaces"][space]["maps"].items():
            path = fits / meta["path"]
            if sha(path) != meta["sha256"]:
                raise ValueError("Frozen map hash mismatch")
            x = atom_x if space == "atom" else np.asarray(relation_queries)
            transformed = apply(path, x)
            scores = (
                normalize(transformed) @ gallery.T
                if space == "atom"
                else rel_score(transformed, target)
            )
            record(
                space,
                name,
                scores,
                positive if space == "atom" else relation_positive,
                groups if space == "atom" else relation_groups,
            )
    contrasts = {}
    for key, values in per_group.items():
        baseline = per_group[key.split("-")[0] + "-target-native"]
        if key.endswith("native"):
            continue
        ci = interval([v - baseline[g] for g, v in values.items()], family=240)
        ci["noninferiority_margin"] = 0.05
        ci["gate"] = (
            "PASS_COMPONENT"
            if ci.get("lower", -1) >= -0.05
            else "FAIL_COMPONENT"
            if ci["status"] != "INCONCLUSIVE"
            else "INCONCLUSIVE"
        )
        contrasts[key] = ci
    secondary = {}
    selection_path = Path("docs/semantic-perception/cycle-11-selection.json")
    if selection_path.exists():
        selected = json.loads(selection_path.read_text())
        direction = lock.get("direction", "bge-to-mxbai")
        for space in ("atom", "relation"):
            name = selected["unconditioned_maps"][direction][space]
            baseline = per_group.get(space + "-" + name)
            if baseline:
                for key, values in per_group.items():
                    if key.startswith(space + "-") and not key.endswith("native"):
                        ci = interval(
                            [v - baseline[g] for g, v in values.items()], family=240
                        )
                        ci.update(
                            baseline=name,
                            required_gain=0.03,
                            gate="PASS_COMPONENT"
                            if ci.get("lower", -1) >= 0.03
                            else "FAIL_COMPONENT"
                            if ci["status"] != "INCONCLUSIVE"
                            else "INCONCLUSIVE",
                        )
                        secondary[key] = ci
    save(
        output / "results.json",
        dict(
            split=split,
            results=results,
            contrasts=contrasts,
            secondary_contrasts=secondary,
            per_source_mrr=per_group,
            fit_pairs=lock["pairs"],
            direction=lock.get("direction", "bge-to-mxbai"),
            new_neural_forwards=0,
            query_policy="Source-only transferred queries; target-native control separately encoded and cached",
            concepts="UNAVAILABLE",
            annotation_scope="Entity cluster candidate retrieval and annotated-positive predicate classification, not full contextual grounding",
        ),
    )
    print(json.dumps(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument(
        "--pairs", type=int, choices=[1000, 5000, 10000, 25000, 50000], default=1000
    )
    p.add_argument(
        "--direction", choices=["bge-to-mxbai", "mxbai-to-bge"], default="bge-to-mxbai"
    )
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fits", default=".semantic/cycle-11/alignment-1000")
    p.add_argument("--split", choices=["development", "final"], default="development")
    a = p.parse_args()
    fit(a.cache, a.output, a.pairs, a.direction) if a.fit else evaluate(
        a.split, a.cache, a.fits, a.output
    )
