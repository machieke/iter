"""Locked intended-output, marked-target, documented MRL and separate WiC tasks."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit
from perception.transfer import PairedMoments, fit_moments

from .cycle4 import PAIRS, scores
from .cycle4_corpus import load, save
from .cycle4_evaluate import decision_thresholds
from .cycle4_metrics import (
    fit_calibration,
    interval,
    probabilities,
    probability_summary,
    summary,
)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def output_methods(root):
    root = Path(root)
    rows, inventory = load(root)
    methods = {}
    for representation in ("intended-output", "marked-target"):
        caches = {
            m: np.load(root / "extras" / f"{representation}-{m}.npz")
            for m in range(3)
            if (root / "extras" / f"{representation}-{m}.npz").exists()
            and (root / "extras" / f"{representation}-{m}.json").exists()
        }
        if not caches:
            continue
        ids = next(iter(caches.values()))["ids"]
        if not all(np.array_equal(ids, cache["ids"]) for cache in caches.values()):
            raise ValueError("Output representation pairs differ")
        train = np.array(
            [i for i, index in enumerate(ids) if rows[index]["split"] == "train"]
        )
        for m, cache in caches.items():
            methods[f"native-{representation}-{m}"] = dict(
                source=m,
                target=m,
                representation=representation,
                dimension=1024,
                linear=None,
                offset=None,
            )
        for a, b in PAIRS:
            if a not in caches or b not in caches:
                continue
            linear, offset, info = fit_moments(
                PairedMoments.from_arrays(
                    caches[a]["vectors"][train], caches[b]["vectors"][train]
                )
            )
            methods[f"transfer-{representation}-{a}-{b}"] = dict(
                source=a,
                target=b,
                representation=representation,
                dimension=1024,
                linear=linear,
                offset=offset,
                diagnostics=info,
            )
        if representation == "intended-output":
            for m, dimensions in ((0, (64, 128, 256, 512, 768)), (2, (512,))):
                if m not in caches:
                    continue
                for d in dimensions:
                    methods[f"native-MRL-{m}-{d}"] = dict(
                        source=m,
                        target=m,
                        representation=representation,
                        dimension=d,
                        linear=None,
                        offset=None,
                        mrl=True,
                    )
            for a, b in ((0, 2), (2, 0)):
                if a not in caches or b not in caches:
                    continue
                for d in (512, 1024):
                    linear, offset, info = fit_moments(
                        PairedMoments.from_arrays(
                            caches[a]["vectors"][train, :d],
                            caches[b]["vectors"][train, :d],
                        )
                    )
                    methods[f"transfer-MRL-{a}-{b}-{d}"] = dict(
                        source=a,
                        target=b,
                        representation=representation,
                        dimension=d,
                        linear=linear,
                        offset=offset,
                        diagnostics=info,
                        mrl=True,
                    )
        for name, method in methods.items():
            if method["representation"] != representation or "file" in method:
                continue
            path = root / "extras" / (name + "-map.npz")
            if method["linear"] is not None:
                np.savez(path, linear=method.pop("linear"), offset=method.pop("offset"))
                method["file"] = str(path)
            else:
                method.pop("linear")
                method.pop("offset")
    hashes = {}
    for method in methods.values():
        method["inventory_hash"] = digest(inventory)
        method["source_query_passes"] = 1
        method["target_query_passes"] = 0
        method["artifacts"] = {}
        for role in ("source", "target"):
            path = root / "extras" / f"{method['representation']}-{method[role]}.npz"
            if str(path) not in hashes:
                hashes[str(path)] = sha256(path)
            method["artifacts"][str(path)] = hashes[str(path)]
            method[role + "_contract"] = json.loads(
                path.with_suffix(".json").read_text()
            )["contract"]
        if "file" in method:
            method["artifacts"][method["file"]] = sha256(method["file"])
    return methods


def predict(root, method, ids):
    root = Path(root)
    a, b, d = method["source"], method["target"], method["dimension"]
    source = np.load(root / "extras" / f"{method['representation']}-{a}.npz")
    target = np.load(root / "extras" / f"{method['representation']}-{b}.npz")
    positions = np.searchsorted(source["ids"], ids)
    if not np.array_equal(source["ids"][positions], ids):
        raise ValueError("Missing auxiliary query")
    q = source["vectors"][positions, :d]
    p = target["prototypes"][:, :d]
    if "file" in method:
        fit = np.load(method["file"])
        q = q @ fit["linear"] + fit["offset"]
    return scores(q, p)


def wic_scores(root):
    root = Path(root)
    rows = json.loads((root / "wic-rows.json").read_text())
    excluded = (
        set(
            json.loads((root / "wic-near-exclusions.json").read_text())[
                "excluded_pairs"
            ]
        )
        if (root / "wic-near-exclusions.json").exists()
        else set()
    )
    pairs = defaultdict(list)
    for i, r in enumerate(rows):
        if r["pair_id"] not in excluded:
            pairs[r["pair_id"]].append(i)
    ordered = sorted(pairs)
    if any(len(pairs[p]) != 2 for p in ordered):
        raise ValueError("WiC pair missing a side")
    indices = np.array(
        [sorted(pairs[p], key=lambda i: rows[i]["side"]) for p in ordered]
    )
    methods = {}
    for m in range(3):
        if (
            not (root / "extras" / f"wic-{m}.npy").exists()
            or not (root / "extras" / f"wic-{m}.json").exists()
        ):
            continue
        x = np.load(root / "extras" / f"wic-{m}.npy")
        methods[f"native-{m}"] = np.sum(
            unit(x[indices[:, 0]]) * unit(x[indices[:, 1]]), axis=1
        )
        for b in range(3):
            if b == m:
                continue
            fit = np.load(root / "maps" / f"absolute-{m}-{b}-50000-0.npz")
            y = x @ fit["linear"] + fit["offset"]
            methods[f"transfer-{m}-{b}"] = np.sum(
                unit(y[indices[:, 0]]) * unit(y[indices[:, 1]]), axis=1
            )
    pair_rows = [
        dict(
            id=p,
            expression=rows[pairs[p][0]]["expression"],
            split=rows[pairs[p][0]]["split"],
        )
        for p in ordered
    ]
    return pair_rows, methods


def calibrate(root):
    root = Path(root)
    rows, inventory = load(root)
    methods = output_methods(root)
    cal = np.array([i for i, r in enumerate(rows) if r["split"] == "calibration"])
    dev = np.array([i for i, r in enumerate(rows) if r["split"] == "development"])
    cr, dr = [rows[i] for i in cal], [rows[i] for i in dev]
    report = dict(
        methods=methods,
        calibration={},
        wic={},
        final_labels_opened=False,
        selection_id=json.loads((root / "selection-lock.json").read_text())[
            "selection_id"
        ],
    )
    for name, method in methods.items():
        identity = "cycle4-auxiliary:" + digest([name, method, report["selection_id"]])
        fit = fit_calibration(predict(root, method, cal), cr, inventory, True, identity)
        dev_scores = predict(root, method, dev)
        p = probabilities(dev_scores, dr, inventory, fit, identity)
        report["calibration"][name] = dict(
            calibrator=fit,
            thresholds=decision_thresholds(
                p, dr, inventory, np.any(dev_scores != 0, axis=1)
            ),
        )
        print("Auxiliary calibrated", name, flush=True)
    wr, ws = wic_scores(root)
    report["wic_artifacts"] = {
        str(path): sha256(path)
        for path in [root / "extras" / f"wic-{m}.npy" for m in range(3)]
        + [root / "maps" / f"absolute-{a}-{b}-50000-0.npz" for a, b in PAIRS]
        + [
            root / "wic-rows.json",
            root / "wic-selection-labels.json",
            root / "wic-near-exclusions.json",
        ]
        if path.exists()
    }
    labels = json.loads((root / "wic-selection-labels.json").read_text())
    dev = np.array([i for i, r in enumerate(wr) if r["split"] == "development"])
    cal = np.array([i for i, r in enumerate(wr) if r["split"] == "calibration"])
    for name, value in ws.items():
        y = np.array([labels[wr[i]["id"]] for i in dev], bool)
        choices = []
        for threshold in np.linspace(-1, 1, 201):
            correct = (value[dev] >= threshold) == y
            score = np.mean([correct[y == label].mean() for label in (False, True)])
            choices.append((float(score), float(threshold)))
        score, threshold = max(choices, key=lambda p: (p[0], p[1]))
        x = np.column_stack([value[cal], np.ones(len(cal))])
        target = np.array([labels[wr[i]["id"]] for i in cal], float)
        w = np.zeros(2)
        for _ in range(60):
            p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
            step = np.linalg.solve(
                (x.T * (p * (1 - p))) @ x + 0.01 * np.eye(2),
                x.T @ (p - target) + 0.01 * w,
            )
            w -= step
            if np.max(abs(step)) < 1e-8:
                break
        report["wic"][name] = dict(
            threshold=threshold,
            development_balanced_accuracy=score,
            calibration_weights=w.tolist(),
            test_labels_opened=False,
        )
    report["lock_id"] = "cycle4-auxiliary-lock:" + digest(report)
    save(root / "auxiliary-lock.json", report)


def evaluate(root):
    root = Path(root)
    lock = json.loads((root / "auxiliary-lock.json").read_text())
    if lock["lock_id"] != "cycle4-auxiliary-lock:" + digest(
        {k: v for k, v in lock.items() if k != "lock_id"}
    ):
        raise ValueError("Auxiliary calibration lock integrity mismatch")
    artifacts = dict(lock["wic_artifacts"])
    for method in lock["methods"].values():
        artifacts.update(method["artifacts"])
    for path, checksum in artifacts.items():
        if sha256(path) != checksum:
            raise ValueError("Auxiliary artifact changed after calibration lock")
    rows, inventory = load(root, final=True)
    if any(
        method["inventory_hash"] != digest(inventory)
        for method in lock["methods"].values()
    ):
        raise ValueError("Auxiliary inventory changed after calibration lock")
    ids = np.array([i for i, r in enumerate(rows) if r["split"] == "evaluation"])
    rr = [rows[i] for i in ids]
    tracks = {
        "all": np.arange(len(ids)),
        "source_disjoint": np.array(
            [i for i, r in enumerate(rr) if r["track"] == "source_disjoint"]
        ),
    }
    report = dict(
        lock_id=lock["lock_id"],
        methods={},
        wic={},
        primary_1024_models_MRL_invalid_or_unexecuted_dimensions=[
            16,
            1536,
            2048,
            2560,
            3072,
            4096,
        ],
    )
    for name, method in lock["methods"].items():
        value = predict(root, method, ids)
        fit = lock["calibration"][name]["calibrator"]
        thresholds = lock["calibration"][name]["thresholds"]
        report["methods"][name] = {}
        for track, subset in tracks.items():
            r = [rr[i] for i in subset]
            p = probabilities(value[subset], r, inventory, fit, fit["identity"])
            report["methods"][name][track] = dict(
                gated=summary(value[subset], r, inventory, True),
                ungated=summary(value[subset], r, inventory, False),
                open_set=probability_summary(
                    p,
                    r,
                    inventory,
                    thresholds["known"],
                    thresholds["unknown"],
                    decision_eligible=np.any(value[subset] != 0, axis=1),
                ),
            )
    wr, ws = wic_scores(root)
    labels = json.loads((root / "sealed-wic-labels.json").read_text())
    test = np.array([i for i, r in enumerate(wr) if r["split"] == "evaluation"])
    y = np.array([labels[wr[i]["id"]] for i in test], bool)
    pair_rows = [wr[i] for i in test]
    correct_by_method = {}
    for name, value in ws.items():
        if name not in lock["wic"]:
            continue
        correct = (value[test] >= lock["wic"][name]["threshold"]) == y
        correct_by_method[name] = correct
        p = 1 / (
            1
            + np.exp(
                -np.clip(
                    np.column_stack([value[test], np.ones(len(test))])
                    @ lock["wic"][name]["calibration_weights"],
                    -30,
                    30,
                )
            )
        )
        report["wic"][name] = dict(
            samples=len(test),
            accuracy=float(correct.mean()),
            balanced_accuracy=float(
                np.mean([correct[y == label].mean() for label in (False, True)])
            ),
            brier=float(np.mean((p - y) ** 2)),
            nll=float(np.mean(-np.log(np.maximum(np.where(y, p, 1 - p), 1e-300)))),
            same_sense_count=int(y.sum()),
            controlled_minimal_edits=False,
            accuracy_expression_interval=interval(
                correct, np.zeros(len(test)), pair_rows, "mean", "expression"
            ),
        )
    report["wic_comparisons"] = {}
    for a, b in PAIRS:
        name = f"transfer-{a}-{b}"
        for reference in (f"native-{a}", f"native-{b}"):
            if name in correct_by_method and reference in correct_by_method:
                report["wic_comparisons"][name + ":" + reference] = dict(
                    exploratory=True,
                    accuracy_difference=interval(
                        correct_by_method[name],
                        correct_by_method[reference],
                        pair_rows,
                        "mean",
                        "expression",
                    ),
                )
    save(root / "auxiliary-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["calibrate", "evaluate"])
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    globals()[args.stage](args.root)
