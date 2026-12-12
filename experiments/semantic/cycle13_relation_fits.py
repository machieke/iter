"""Three source-resampled matched-positive fits; no negative-label invention."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.context_relations import RelationScorer
from .cycle4_corpus import save
from .cycle8_corpus import sha


def transform(x, mode):
    z = np.array(x, copy=True)
    if mode.startswith("event"):
        z[:, :256] = 0  # Context/verb pools and parser role flags only, same positives.
    elif mode.startswith("evidence"):
        # Bounded source-distance interaction; no additional inferred support.
        z[:, :256] *= (1 - 0.5 * np.abs(z[:, 384]))[:, None]
    return z


def run(base, output):
    base, output = Path(base), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    x = np.load(base / "training-features.npz", allow_pickle=False)["x"]
    meta = json.loads((base / "training-labels.json").read_text())
    groups = sorted(set(meta["sources"]))
    fits = {}
    for seed in range(3):
        selected = np.random.default_rng(seed).choice(groups, len(groups), replace=True)
        indices = np.concatenate(
            [np.flatnonzero(np.asarray(meta["sources"]) == g) for g in selected]
        )
        labels = [meta["labels"][i] for i in indices]
        for mode in ["prototype", "linear", "event", "evidence"]:
            name = f"{mode}-{seed}"
            model = RelationScorer(
                "prototype" if mode == "prototype" else "linear"
            ).fit(transform(x[indices], mode), labels)
            path = output / f"{name}.npz"
            model.save(path)
            fits[name] = dict(
                path=str(path),
                sha256=sha(path),
                seed=seed,
                features=x.shape[1],
                examples=len(indices),
                classes=len(model.classes),
            )
    save(
        output / "fits.json",
        dict(
            fits=fits,
            sources=len(groups),
            examples=len(x),
            seeds=[0, 1, 2],
            supervision="Same source-resampled annotated positives; no calibrated NONE or confidence claim",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.base, a.output)
