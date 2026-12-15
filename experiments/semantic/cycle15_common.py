"""Cycle 15 immutable cohort access and source-paired component statistics."""

import json
import subprocess
from pathlib import Path
import numpy as np
from .cycle8_corpus import sha
from .cycle14_common import message as message

ROOT = Path(".semantic/cycle-15")
OLD = Path(".semantic/cycle-14")
PUBLIC = Path("docs/semantic-perception")


def cohort(split, dataset="role"):
    lock = json.loads((PUBLIC / "cycle-15-data-lock.json").read_text())
    path = OLD / f"{dataset}-corpus.json"
    assert sha(path) == lock["reused_artifacts"][str(path)]
    rows = json.loads(path.read_text())["final" if split == "regression15" else split]
    if split == "regression15":
        selection = PUBLIC / "cycle-15-selection.json"
        subprocess.check_call(
            ["git", "ls-files", "--error-unmatch", str(selection)],
            stdout=subprocess.DEVNULL,
        )
        if (
            subprocess.check_output(["git", "show", f"HEAD:{selection}"])
            != selection.read_bytes()
        ):
            raise ValueError(
                "Commit the exact Cycle15 selection before regression access"
            )
        frozen = json.loads(selection.read_text())
        for file, value in frozen["source_hashes"].items():
            if sha(file) != value:
                raise ValueError("Cycle15 frozen source changed: " + file)
        sealed = OLD / f"{dataset}-final-labels.json"
        sealed.chmod(0o600)
        try:
            assert sha(sealed) == lock["reused_artifacts"][str(sealed)]
            labels = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
        rows = [dict(r, labels=labels[r["id"]]) for r in rows]
    return rows


def paired(records, baseline, treatment, metric, family=5):
    """Resample source groups; micro recomputes pooled counts each draw."""
    by = {arm: {} for arm in [baseline, treatment]}
    for r in records:
        if r["arm"] in by:
            by[r["arm"]].setdefault(r["source"], []).append(r[metric])
    sources = sorted(set(by[baseline]) | set(by[treatment]))
    assert set(by[baseline]) == set(by[treatment]), (
        "Missing arm source must be recorded as failure"
    )
    arrays = []
    for arm in [baseline, treatment]:
        arrays.append(
            np.array(
                [
                    [sum(m[k] for m in by[arm][s]) for k in ["tp", "predicted", "gold"]]
                    for s in sources
                ],
                float,
            )
        )

    def f1(a):
        if metric == "usable_attachment_recall":
            return np.divide(
                a[..., 0], a[..., 2], out=np.zeros(a.shape[:-1]), where=a[..., 2] != 0
            )
        return np.divide(
            2 * a[..., 0],
            a[..., 1] + a[..., 2],
            out=np.zeros(a.shape[:-1]),
            where=(a[..., 1] + a[..., 2]) != 0,
        )

    draws = np.random.default_rng(15).integers(0, len(sources), (10000, len(sources)))
    result = {}
    for kind in ["macro", "micro"]:
        stats = [
            f1(a)[draws].mean(1) if kind == "macro" else f1(a[draws].sum(1))
            for a in arrays
        ]
        points = [
            float(f1(a).mean() if kind == "macro" else f1(a.sum(0))) for a in arrays
        ]
        delta = stats[1] - stats[0]
        q = [0.05 / family / 2, 1 - 0.05 / family / 2]
        result[kind] = dict(
            reference=points[0],
            treatment=points[1],
            difference=points[1] - points[0],
            difference_interval=np.quantile(delta, q).tolist(),
            reference_interval=np.quantile(stats[0], q).tolist(),
            treatment_interval=np.quantile(stats[1], q).tolist(),
        )
    return dict(
        result,
        sources=len(sources),
        replicates=10000,
        seed=15,
        family=family,
        status="EXPOSED_REGRESSION_OR_DEVELOPMENT",
        unit="source",
    )
