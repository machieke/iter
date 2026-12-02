"""Development-estimated stage costs/gains and cached matched-budget policy replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from perception.anytime import AnytimePolicy, StageEstimate
from perception.contracts import UNKNOWN

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle6_extract import PairCache
from .cycle6_primary import Scores, posterior


def costs(scores):
    result = {}
    for model in range(3):
        path = scores.root / "jobs" / f"native-{model}-full.log"
        seconds = 0.0
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("role") == "query":
                seconds += row["seconds"]
        if seconds <= 0:
            raise ValueError("Missing native query timing")
        result[f"native-{model}"] = seconds / len(scores.rows)
    templates = json.loads((scores.root / "candidate-selection.json").read_text())
    for model in range(2):
        cache = PairCache(
            scores.data, model, templates["models"][str(model)]["template"]
        )
        seconds = sum(
            json.loads(p.read_text())["seconds"]
            for p in cache.path.glob("shard-*.json")
        )
        result[f"candidate-{model}"] = seconds / len(scores.rows)
    return result


def select(root):
    root = Path(root)
    scores = Scores(root)
    primary = json.loads((root / "primary-selection.json").read_text())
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
        timing_scope="Measured shared-machine amortized query/pair inference, including model load in first batch; dictionary construction excluded",
        replay_scope="Cached predictions with modeled stage costs; not measured end-to-end wall-clock guarantees",
        limitations="Global development gains; no learned per-context gain model or additional-evidence acquisition service",
    )
    save(root / "anytime-selection.json", result)
    save("docs/semantic-perception/cycle-6-anytime-selection.json", result)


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
    save("docs/semantic-perception/cycle-6-anytime-metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-6")
    a = p.parse_args()
    select(a.root) if a.stage == "selection" else evaluate(a.root)
