"""Exploratory controls separating projection, centering and target-memory width.

Primary full-width scores restore the target mean; reduced PCA-space cosine does
not. These controls expose that scoring difference without changing the locked
primary configurations or fitting anything to final labels.
"""

import argparse
import json

import numpy as np

from perception.alignment import TransformationRegistry, normalize
from perception.contracts import digest
from perception.transfer import PairedMoments, fit_moments, pca_basis

from .cycle3 import PAIRS, load, save
from .cycle3_corpus import nested_order
from .cycle3_metrics import (
    fit_temperature,
    paired_interval,
    probabilities,
    probability_summary,
    rank_summary,
    retrieval_rows,
)


def run(root):
    root, rows, inventory, metadata, arrays, train = load(root)
    lock = json.loads((root / "selection-lock.json").read_text())
    base = json.loads((root / "report-base.json").read_text())
    train_rows = [rows[i] for i in train]
    chosen = train[nested_order(train_rows, 0)[:50000]]
    qids = [i for i, r in enumerate(rows) if r["split"] != "train"]
    query = [rows[i] for i in qids]
    cal = [i for i, r in enumerate(query) if r["split"] == "calibration"]
    final = [i for i, r in enumerate(query) if r["split"] == "evaluation"]
    calrows = [query[i] for i in cal]
    finalrows = [query[i] for i in final]
    x = [
        np.asarray(a[v, chosen], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    q = [
        np.asarray(a[v, qids], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    p = [
        np.asarray(a[v, len(rows) :], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    pc = [pca_basis(a, 16) for a in x]
    registry = TransformationRegistry(root / "transforms")
    result = {
        "status": "exploratory scoring controls added after primary width results; no selection changes",
        "methods": {},
        "paired_mrr": {},
    }
    scores = {}
    for i in range(3):
        scores[f"native-centered-{i}"] = (
            normalize(q[i] - pc[i][0]) @ normalize(p[i] - pc[i][0]).T
        )
    for a, b in PAIRS:
        transform = registry.get(base["transform_ids"][f"{a}->{b}"])
        transformed = transform.apply(q[a], transform.source_space_id)
        scores[f"full-centered-{a}-{b}"] = (
            normalize(transformed - pc[b][0]) @ normalize(p[b] - pc[b][0]).T
        )
        ax = (x[a] - pc[a][0]) @ pc[a][1]
        by = (x[b] - pc[b][0]) @ pc[b][1]
        r, o, _ = fit_moments(PairedMoments.from_arrays(ax, by))
        z = ((q[a] - pc[a][0]) @ pc[a][1]) @ r + o
        lifted = z @ pc[b][1].T + pc[b][0]
        scores[f"d16-lifted-native-memory-{a}-{b}"] = (
            normalize(lifted) @ normalize(p[b]).T
        )
    per_query = {}
    for name, value in scores.items():
        entry = {}
        for gated in (False, True):
            policy = "gated" if gated else "ungated"
            identity = digest(
                [name, policy, lock["selection_id"], base["transform_ids"]]
            )
            fitted = fit_temperature(value[cal], calrows, inventory, gated, identity)
            pvalues = probabilities(
                value[final], finalrows, inventory, fitted, identity
            )
            entry[policy] = {
                "retrieval": rank_summary(value[final], finalrows, inventory, gated),
                "probability": probability_summary(pvalues, finalrows, inventory),
                "calibration": fitted,
            }
        result["methods"][name] = entry
        per_query[name] = retrieval_rows(value[final], finalrows, inventory)["mrr"]
        print("Scoring control", name, flush=True)
    for a, b in PAIRS:
        full = np.load(root / "scores" / f"transfer-d768-{a}-{b}.npy", mmap_mode="r")[
            final
        ]
        reduced = np.load(root / "scores" / f"transfer-d16-{a}-{b}.npy", mmap_mode="r")[
            final
        ]
        full_values = retrieval_rows(full, finalrows, inventory)["mrr"]
        reduced_values = retrieval_rows(reduced, finalrows, inventory)["mrr"]
        result["paired_mrr"][f"{a}->{b}"] = {
            "native_memory_full_vs_lifted_16": paired_interval(
                full_values,
                per_query[f"d16-lifted-native-memory-{a}-{b}"],
                [r["document"] for r in finalrows],
            ),
            "centered_cosine_full_vs_16": paired_interval(
                per_query[f"full-centered-{a}-{b}"],
                reduced_values,
                [r["document"] for r in finalrows],
            ),
        }
    save(root / "projection-controls.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    run(parser.parse_args().root)
