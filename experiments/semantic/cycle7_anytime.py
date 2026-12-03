"""Development-estimated stage costs/gains and cached matched-budget policy replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from perception.anytime import AnytimePolicy
from perception.contracts import UNKNOWN

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle7_extract import PairCache
from .cycle7_primary import Scores, posterior


def costs(scores):
    result = {}
    development_count = len(scores.ids["development"])
    nonfinal = sorted(
        (i for i, r in enumerate(scores.rows) if r["split"] != "final"),
        key=lambda i: (len(scores.rows[i]["text"]), i),
    )
    chunks = [nonfinal[i : i + 64] for i in range(0, len(nonfinal), 64)]
    for model in range(3):
        path = (
            scores.root
            / "jobs"
            / ("native-qwen.log", "native-bge.log", "native-mixedbread.log")[model]
        )
        seconds = 0.0
        query_records = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("role") == "query":
                query_records.append(row)
        if len(query_records) < len(chunks):
            raise ValueError("Incomplete nonfinal query timing")
        for record, chunk in zip(query_records, chunks):
            if record["failed"] or record["remaining"] != len(nonfinal) - (
                nonfinal.index(chunk[0]) + len(chunk)
            ):
                raise ValueError(
                    "Query timing does not match frozen nonfinal input order"
                )
            development = sum(scores.rows[i]["split"] == "development" for i in chunk)
            seconds += record["seconds"] * development / len(chunk)
        if seconds <= 0:
            raise ValueError("Missing native query timing")
        result[f"native-{model}"] = seconds / development_count
    templates = json.loads((scores.root / "candidate-selection.json").read_text())
    for model in range(2):
        cache = PairCache(
            scores.data, model, templates["models"][str(model)]["template"]
        )
        seconds = 0.0
        for path in cache.path.glob("shard-*.json"):
            shard = json.loads(path.read_text())
            splits = [
                scores.rows[scores.data.pairs[i][0]]["split"] for i in shard["ids"]
            ]
            development = splits.count("development")
            if development and "final" in splits:
                raise ValueError(
                    "Development cost estimate cannot use a final-input batch"
                )
            if development:
                seconds += shard["seconds"] * development / len(splits)
        result[f"candidate-{model}"] = seconds / development_count
    return result


def select(root):
    root = Path(root)
    scores = Scores(root)
    calibration = json.loads((root / "primary-calibration.json").read_text())
    names = [f"native-{m}" for m in range(3)] + [f"candidate-{m}" for m in range(2)]
    measured = costs(scores)
    ids = scores.ids["development"]
    rows = [scores.rows[i] for i in ids]

    def correct(name):
        rank = scores.rank(name, ids)
        cal = calibration["models"][name]
        p = posterior(rank, rows, cal["fit"], cal["temperature"])
        return np.array(
            [
                ((not r["targets"]) if u > confidence else best in r["targets"])
                for r, u, confidence, best in zip(
                    rows, p["unknown"], p["confidence"], rank["best"]
                )
            ]
        )

    baseline = correct("lexical")
    estimate = {
        name: dict(
            risk_reduction=float(correct(name).mean() - baseline.mean()),
            seconds=measured[name],
            observations=len(ids),
            dataset_hash=sha(root / "corpus-summary.json"),
            split="development",
        )
        for name in names
    }
    result = dict(
        estimates=estimate,
        stages=names,
        baseline="lexical",
        extraction_operation_cost=1,
        fixed_order=names,
        development_accuracy=float(baseline.mean()),
        urgency=1.0,
        consequence=1.0,
        timing_scope="Development-attributed query/pair costs from nonfinal batches only, allocating mixed-batch seconds equally per input; dictionary construction and final-input timings excluded. Shared-machine, not isolated single-request latency.",
        replay_scope="Cached predictions with modeled stage costs; not measured end-to-end wall-clock guarantees",
        limitations="Global development gains; no learned per-context gain model or additional-evidence acquisition service",
    )
    save(root / "anytime-selection.json", result)
    save("docs/semantic-perception/cycle-7-anytime-selection.json", result)


def evaluate(root):
    root = Path(root)
    scores = Scores(root, True)
    lock = json.loads((root / "anytime-selection.json").read_text())
    calibration = json.loads((root / "primary-calibration.json").read_text())
    ids = scores.ids["final"]
    rows = [scores.rows[i] for i in ids]
    known = np.array([bool(r["targets"]) for r in rows])
    outcomes = {}
    for name in ["lexical"] + lock["stages"]:
        rank = scores.rank(name, ids)
        cal = calibration["models"][name]
        p = posterior(rank, rows, cal["fit"], cal["temperature"])
        threshold = cal["development_policy"]
        prediction = [
            (
                UNKNOWN
                if u >= threshold["unknown_threshold"] or not avail
                else best if confidence >= threshold["known_threshold"] else None
            )
            for u, confidence, avail, best in zip(
                p["unknown"], p["confidence"], rank["available"], rank["best"]
            )
        ]
        prediction = [
            p if complete else None
            for p, complete in zip(prediction, rank["execution_complete"])
        ]
        outcomes[name] = prediction
    result = dict(
        scope=lock["replay_scope"],
        timing=lock["timing_scope"],
        observations=len(ids),
        policies={},
    )
    for mode in ("fixed", "adaptive"):
        policy = AnytimePolicy(lock["estimates"], mode=mode)
        for label, seconds, operations in [
            (str(n) + "-operations", 1e9, n) for n in (1, 2, 4)
        ] + [(str(t) + "-seconds", t, 4) for t in (0.05, 0.5, 5.0)]:
            selected = policy.select(lock["stages"], seconds, operations - 1)
            # Last scheduled stage owns a replacing context snapshot; no independent-score multiplication.
            owner = selected[-1] if selected else "lexical"
            prediction = outcomes[owner] if selected else [None] * len(rows)
            correct = np.array(
                [
                    p in r["targets"] if r["targets"] else p == UNKNOWN
                    for p, r in zip(prediction, rows)
                ]
            )
            accept = np.array([p is not None and p != UNKNOWN for p in prediction])
            result["policies"][mode + "/" + label] = dict(
                selected_stages=selected,
                modeled_seconds=sum(lock["estimates"][s]["seconds"] for s in selected),
                used_operations=1 + len(selected),
                accuracy_including_abstentions=float(correct.mean()),
                known_coverage=float(accept[known].mean()),
                accepted=int(accept.sum()),
                selective_error=(
                    float((~correct)[accept].mean()) if accept.any() else None
                ),
                accepted_unknowns=int((accept & ~known).sum()),
                abstentions=sum(p is None for p in prediction),
            )
    save(root / "anytime-results.json", result)
    save("docs/semantic-perception/cycle-7-anytime-metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "select", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    select(a.root) if a.stage in {"selection", "select"} else evaluate(a.root)
