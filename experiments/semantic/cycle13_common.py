"""Frozen cohort access and source-cluster statistics shared by Cycle 12 drivers."""

import json
import subprocess
from pathlib import Path

import numpy as np

from perception.contracts import Message
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-13")


def cohort(split, root=ROOT, dataset="component"):
    root = Path(root)
    lock = json.loads((root / f"{dataset}-data-lock.json").read_text())
    if (
        sha(root / f"{dataset}-corpus.json")
        != lock["artifacts"][f"{dataset}-corpus.json"]
    ):
        raise ValueError("Corpus hash mismatch")
    rows = json.loads((root / f"{dataset}-corpus.json").read_text())[split]
    if split == "final":
        selection = Path("docs/semantic-perception/cycle-13-selection.json")
        subprocess.check_call(
            ["git", "ls-files", "--error-unmatch", str(selection)],
            stdout=subprocess.DEVNULL,
        )
        if subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "perception",
                "utils.py",
                "iter.metta",
                "tools/semantic_atoms.py",
                "experiments/semantic/cycle13*",
                str(selection),
                "docs/semantic-perception/cycle-13-calibration-lock.json",
            ],
            text=True,
        ).strip():
            raise ValueError("Commit implementation and selection before final labels")
        frozen = json.loads(selection.read_text())
        for path, expected in frozen["source_hashes"].items():
            if sha(path) != expected:
                raise ValueError("Frozen source changed: " + path)
        sealed = root / f"{dataset}-final-labels.json"
        sealed.chmod(0o600)
        try:
            if sha(sealed) != lock["artifacts"][sealed.name]:
                raise ValueError("Final label hash mismatch")
            gold = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
        rows = [dict(r, labels=gold[r["id"]]) for r in rows]
    return rows


def message(row):
    return Message(
        row["id"],
        "redocred",
        "component-source",
        "2026-12-12T00:00:00Z",
        row["text"],
        row["id"],
    )


def interval(differences, family=12):
    differences = np.asarray(differences, dtype=float)
    if len(differences) < 20:
        return dict(
            status="INCONCLUSIVE",
            groups=len(differences),
            mean=float(differences.mean()) if len(differences) else None,
        )
    means = (
        np.random.default_rng(13)
        .choice(differences, (10000, len(differences)), replace=True)
        .mean(1)
    )
    alpha = 0.05 / family
    return dict(
        status="COMPONENT_DIAGNOSTIC",
        groups=len(differences),
        mean=float(differences.mean()),
        lower=float(np.quantile(means, alpha / 2)),
        upper=float(np.quantile(means, 1 - alpha / 2)),
        family=family,
        seed=13,
        replicates=10000,
    )
