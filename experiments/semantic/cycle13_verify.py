"""Deterministic selected refits and fresh corpus reconstruction hash verification."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.semantic_selection import MentionRanker
from perception.context_relations import RelationScorer
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle13_corpus import build
from .cycle13_relation_fits import transform


def run(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for cycle in [12, 13]:
        root = Path(f".semantic/cycle-{cycle}/relation-fits")
        x = np.load(root / "training-features.npz", allow_pickle=False)["x"]
        meta = json.loads((root / "training-labels.json").read_text())
        for mode in ["prototype", "linear"]:
            a = RelationScorer(mode).fit(x, meta["labels"])
            b = RelationScorer.load(root / f"{mode}.npz")
            drift = max(
                float(np.max(np.abs(getattr(a, k) - getattr(b, k))))
                for k in ["mean", "scale", "weight"]
            )
            assert drift <= 1e-10
            results.append(
                dict(cycle=cycle, kind="cached relation refit", mode=mode, drift=drift)
            )
    root = Path(".semantic/cycle-13/selector-fits")
    data = np.load(root / "training.npz", allow_pickle=False)
    for context in [False, True]:
        x = data["x"].copy()
        if not context:
            x[:, -17:] = 0
        for seed in range(3):
            a = MentionRanker.fit(x, data["y"], data["groups"], context, seed)
            name = f"{'context' if context else 'syntax'}-{seed}"
            b = MentionRanker.load(root / f"{name}.npz")
            drift = max(
                float(np.max(np.abs(getattr(a, k) - getattr(b, k))))
                for k in ["mean", "scale", "weight"]
            )
            assert drift <= 1e-10
            results.append(dict(kind="selector refit", model=name, drift=drift))
    root = Path(".semantic/cycle-13/relation-fits")
    x = np.load(root / "training-features.npz", allow_pickle=False)["x"]
    meta = json.loads((root / "training-labels.json").read_text())
    groups = sorted(set(meta["sources"]))
    for seed in range(3):
        selected = np.random.default_rng(seed).choice(groups, len(groups), replace=True)
        indices = np.concatenate(
            [np.flatnonzero(np.asarray(meta["sources"]) == g) for g in selected]
        )
        labels = [meta["labels"][i] for i in indices]
        for mode in ["prototype", "linear", "event", "evidence"]:
            a = RelationScorer("prototype" if mode == "prototype" else "linear").fit(
                transform(x[indices], mode), labels
            )
            b = RelationScorer.load(
                Path(".semantic/cycle-13/relation-variants") / f"{mode}-{seed}.npz"
            )
            drift = max(
                float(np.max(np.abs(getattr(a, k) - getattr(b, k))))
                for k in ["mean", "scale", "weight"]
            )
            assert drift <= 1e-10
            results.append(
                dict(kind="relation variant refit", model=f"{mode}-{seed}", drift=drift)
            )
    build(out / "corpus")
    hashes = {}
    for dataset in ["component", "role"]:
        lock = json.loads(
            Path(f".semantic/cycle-13/{dataset}-data-lock.json").read_text()
        )
        for filename, expected in lock["artifacts"].items():
            path = out / "corpus" / filename
            sealed = path.stat().st_mode & 0o777 == 0
            if sealed:
                path.chmod(0o600)
            try:
                actual = sha(path)
            finally:
                if sealed:
                    path.chmod(0)
            assert actual == expected, (filename, actual, expected)
            hashes[filename] = actual
    save(
        out / "results.json",
        dict(
            status="PASS",
            refits=results,
            corpus_hashes=hashes,
            scope="Fresh detached source checkout; reused pinned Python environment and local model assets; no independent reinstall; cached-feature refits separated from fresh inference",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.output)
