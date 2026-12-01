"""Matched-supervision lexical identity probes; no sense labels or final tuning."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle4_fit import Data
from .cycle4_metrics import interval


def run(root):
    data = Data(root)
    ids = data.order(0)[:50000]
    counts = Counter(data.rows[i]["expression"] for i in ids)
    labels = sorted(counts, key=lambda x: (-counts[x], x))[:1000]
    lookup = {label: i for i, label in enumerate(labels)}
    use = np.array([i for i in ids if data.rows[i]["expression"] in lookup])
    y = np.array([lookup[data.rows[i]["expression"]] for i in use])
    final = np.array([i for i in data.queries if data.rows[i]["split"] == "evaluation"])
    target = np.array([lookup.get(data.rows[i]["expression"], -1) for i in final])
    report = dict(
        supervision="Same 50k training expression annotations, 1000 most frequent expression classes; no sense labels",
        training_n=len(use),
        training_hash=digest([data.rows[i]["id"] for i in use]),
        classes=len(labels),
        ridge="0.01 * training covariance trace / width",
        final_vocabulary_coverage=float(np.mean(target >= 0)),
        methods={},
        comparisons={},
    )
    outputs = {}
    for model in range(3):
        for residual in (False, True):
            x = data.value(model, use).astype(np.float64)
            q = data.value(model, final).astype(np.float64)
            if residual:
                x = data.subtract(
                    model, x, [data.rows[i] for i in use], "centroid", "none"
                )
                q = data.subtract(
                    model, q, [data.rows[i] for i in final], "centroid", "none"
                )
            mean = x.mean(0)
            x -= mean
            counts_y = np.bincount(y, minlength=len(labels))
            prior = counts_y / len(y)
            covariance = x.T @ x
            cross = np.zeros((len(labels), x.shape[1]))
            np.add.at(cross, y, x)
            penalty = 0.01 * np.trace(covariance) / x.shape[1]
            linear = np.linalg.solve(covariance + penalty * np.eye(x.shape[1]), cross.T)
            pred = ((q - mean) @ linear + prior).argmax(1)
            correct = np.where(target >= 0, pred == target, np.nan)
            name = f"{'centroid-residual' if residual else 'absolute'}-{model}"
            outputs[name] = correct
            report["methods"][name] = dict(
                known_expression_accuracy=float(np.nanmean(correct)),
                class_balanced_accuracy=float(
                    np.mean(
                        [
                            np.mean(correct[target == c])
                            for c in np.unique(target[target >= 0])
                        ]
                    )
                ),
                closed_vocabulary=True,
            )
    rr = [data.rows[i] for i in final]
    for model in range(3):
        report["comparisons"][str(model)] = {
            group: interval(
                outputs[f"centroid-residual-{model}"],
                outputs[f"absolute-{model}"],
                rr,
                "mean",
                group,
            )
            for group in ("document", "expression")
        }
    save(Path(root) / "lexical-probe-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    run(args.root)
