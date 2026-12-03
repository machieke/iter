"""Development-only routing before a single native query encoder is invoked."""

import argparse
from pathlib import Path

import numpy as np

from perception.active import fit_conditional_gain, predict_conditional_gain

from .cycle4_corpus import save
from .cycle7_metrics import paired
from .cycle8_data import Evaluation, read
from .cycle8_evaluate import load_result
from .cycle8_width import folds


def features(rows):
    return np.array(
        [
            [
                np.log1p(len(r["text"])),
                np.log1p(len(r["candidates"])),
                len(r["expression"].split()),
                r["start"] / max(1, len(r["text"])),
            ]
            for r in rows
        ],
        float,
    )


def route(rows, lock):
    x = features(rows)
    predicted = np.column_stack(
        [predict_conditional_gain(fit, x) for fit in lock["fits"]]
    )
    utility = predicted - lock["cost_weight"] * np.array(lock["relative_cost"])
    return np.argmax(utility, axis=1)


def selection(root):
    root = Path(root)
    e = Evaluation(root)
    rows = [r for r in e.rows if r["split"] == "development"]
    values = [load_result(root, "development", f"native-{m}") for m in range(3)]
    y = np.column_stack([np.nan_to_num(v["rr"]) for v in values])
    known = values[0]["known"]
    strongest = int(np.argmax(y[known].mean(0)))
    cost = np.array(
        [
            sum(
                t["seconds"]
                for t in read(f"native-{m}-pilot", root)["timings"]
                if t["role"] == "query"
            )
            / 64
            for m in range(3)
        ]
    )
    relative = cost / cost[strongest]
    x, allocation = features(rows), folds(rows)
    fits, predicted = [], np.zeros_like(y)
    for m in range(3):
        for fold in range(5):
            train, test = allocation != fold, allocation == fold
            if train.sum() >= 2 and test.any():
                fit = fit_conditional_gain(x[train], y[train, m])
                predicted[test, m] = predict_conditional_gain(fit, x[test])
        fits.append(fit_conditional_gain(x, y[:, m]))
    attempts = []
    for weight in (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10):
        selected = np.argmax(predicted - weight * relative, axis=1)
        attempts.append(
            dict(
                weight=weight,
                mean_relative_cost=float(relative[selected].mean()),
                mrr=float(y[np.arange(len(y)), selected][known].mean()),
            )
        )
    eligible = [a for a in attempts if a["mean_relative_cost"] <= 1]
    best = min(eligible, key=lambda a: (-a["mrr"], a["weight"]))
    lock = dict(
        fits=fits,
        cost_weight=best["weight"],
        relative_cost=relative.tolist(),
        pilot_seconds=cost.tolist(),
        strongest_native=strongest,
        selection=attempts,
        folds="Five source/expression connected-component development folds",
        query_encoder_passes=1,
        scope="Pre-encoder text length, candidate count, expression token count and span position only; measured pilot mean encoder cost bounds OOF expected cost relative to strongest development native. Actual end-to-end parity is tested separately; not guaranteed by this nominal constraint.",
    )
    save(root / "encoder-router-selection.json", lock)
    save("docs/semantic-perception/cycle-8-encoder-router-selection.json", lock)


def final(root):
    root = Path(root)
    e = Evaluation(root, True)
    rows = [r for r in e.rows if r["split"] == "final"]
    lock = read("encoder-router-selection", root)
    chosen = route(rows, lock)
    values = [load_result(root, "final", f"native-{m}") for m in range(3)]
    base = values[lock["strongest_native"]]
    rr = np.array([values[m]["rr"][i] for i, m in enumerate(chosen)])
    correct = np.array([values[m]["correct"][i] for i, m in enumerate(chosen)])
    result = dict(
        status="COMPLETED",
        global_mrr=float(np.nanmean(rr)),
        model_counts=np.bincount(chosen, minlength=3).tolist(),
        strongest_native=lock["strongest_native"],
        mrr_difference=paired(rr, base["rr"], rows),
        macro_difference=paired(correct, base["correct"], rows, "macro"),
        live_cost=read("student-live-cost", root)["methods"]["encoder-router"],
        scope=lock["scope"],
    )
    save(root / "encoder-router-results.json", result)
    save("docs/semantic-perception/cycle-8-encoder-router-results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"selection": selection, "final": final}[a.stage](a.root)
