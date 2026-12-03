"""Generalized Procrustes anchor and exact affine direct/two-hop comparisons."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.spectral import compose, procrustes

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as TrainingData
from .cycle6_corpus import sha
from .cycle6_extract import MODES
from .cycle7_evaluate import Evaluation
from .cycle7_metrics import paired


def fit(root):
    root = Path(root)
    data = TrainingData(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    registry = {}
    anchors = {}
    for seed in range(3):
        start = time.monotonic()
        ids = data.order(seed)[:5000].tolist()
        x = {m: np.asarray(caches[m].get(ids), float) for m in caches}
        means = {m: v.mean(0) for m, v in x.items()}
        scales = {m: float(np.linalg.norm(v - means[m])) for m, v in x.items()}
        normalized = {m: (v - means[m]) / scales[m] for m, v in x.items()}
        anchor = normalized[0]
        history = []
        for _ in range(5):
            rotations = {m: procrustes(normalized[m], anchor) for m in x}
            mapped = [normalized[m] @ rotations[m] for m in x]
            anchor = np.mean(mapped, axis=0)
            history.append(float(sum(np.linalg.norm(v - anchor) ** 2 for v in mapped)))
        to_anchor = {
            m: (rotations[m] / scales[m], -means[m] @ rotations[m] / scales[m])
            for m in x
        }
        from_anchor = {m: (rotations[m].T * scales[m], means[m]) for m in x}
        direct = {}
        for source, target in itertools.permutations(range(3), 2):
            a = procrustes(x[source] - means[source], x[target] - means[target])
            direct[source, target] = (a, means[target] - means[source] @ a)
        for source, target in itertools.permutations(range(3), 2):
            via = next(m for m in x if m not in (source, target))
            paths = dict(
                direct=direct[source, target],
                two_hop=compose(direct[source, via], direct[via, target]),
                canonical=compose(to_anchor[source], from_anchor[target]),
            )
            for kind, (a, b) in paths.items():
                name = f"{source}-{target}-{seed}-{kind}"
                reverse = (
                    direct[target, source]
                    if kind == "direct"
                    else (
                        compose(direct[target, via], direct[via, source])
                        if kind == "two_hop"
                        else compose(to_anchor[target], from_anchor[source])
                    )
                )
                ra, rb = compose((a, b), reverse)
                path = root / "joint-maps" / (name + ".npz")
                path.parent.mkdir(exist_ok=True)
                np.savez(path, linear=a, offset=b)
                registry[name] = dict(
                    status="COMPLETED",
                    path=str(path),
                    sha256=sha(path),
                    identity=dict(
                        source=source,
                        target=target,
                        seed=seed,
                        n=5000,
                        kind=kind,
                        training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
                        source_space=caches[source].identity["space_id"],
                        target_space=caches[target].identity["space_id"],
                    ),
                    roundtrip_linear_error=float(np.linalg.norm(ra - np.eye(1024))),
                    roundtrip_offset_error=float(np.linalg.norm(rb)),
                    roundtrip_rank=int(np.linalg.matrix_rank(ra, tol=1e-8)),
                    roundtrip_rank_loss=1024 - int(np.linalg.matrix_rank(ra, tol=1e-8)),
                )
        anchors[str(seed)] = dict(
            iterations=5,
            objective=history,
            scales=scales,
            seconds=time.monotonic() - start,
            scope="Five generalized Procrustes iterations on centered norm-scaled paired data; shared anchor initialized from Qwen, no labels; exact canonical consistency is an algebraic property",
        )
        save(root / "joint-map-registry.json", registry)
        save(root / "joint-anchor-diagnostics.json", anchors)
        print("anchor", seed, flush=True)


def selection(root):
    e = Evaluation(root)
    root = e.root
    registry = json.loads((root / "joint-map-registry.json").read_text())
    metrics = {}
    for name, entry in registry.items():
        metrics[name] = e.mapping(entry, "development")["summary"]
    selected = {}
    for source, target in itertools.permutations(range(3), 2):
        scores = {
            kind: float(
                np.mean(
                    [
                        metrics[f"{source}-{target}-{seed}-{kind}"]["global_mrr"]
                        for seed in range(3)
                    ]
                )
            )
            for kind in ("direct", "two_hop", "canonical")
        }
        selected[f"{source}-{target}"] = dict(
            path=min(scores, key=lambda k: (-scores[k], k)), development=scores
        )
    lock = dict(
        maps=registry,
        directions=selected,
        anchor_hash=sha(root / "joint-anchor-diagnostics.json"),
        routing_enabled=False,
        seed_policy="All three fixed seeds averaged; method chosen only on fresh development",
    )
    save(root / "joint-selection.json", lock)
    save(root / "joint-development.json", metrics)
    save("docs/semantic-perception/cycle-7-joint-selection.json", lock)


def final(root):
    e = Evaluation(root, True)
    root = e.root
    lock = json.loads((root / "joint-selection.json").read_text())
    rows = [r for r in e.rows if r["split"] == "final"]
    report = dict(directions={}, routing_enabled=False)
    for direction, selection in lock["directions"].items():
        values = {}
        metrics = {}
        for kind in ("direct", "two_hop", "canonical"):
            entries = [
                e.mapping(lock["maps"][f"{direction}-{seed}-{kind}"], "final")
                for seed in range(3)
            ]
            values[kind] = np.nanmean([v["rr"] for v in entries], axis=0)
            metrics[kind] = [v["summary"] for v in entries]
        comparisons = {
            kind: paired(values[kind], values["direct"], rows, family=6)
            for kind in ("two_hop", "canonical")
        }
        report["directions"][direction] = dict(
            selected=selection["path"],
            metrics=metrics,
            comparisons=comparisons,
            cycle_diagnostics={
                name: {k: v for k, v in entry.items() if k.startswith("roundtrip")}
                for name, entry in lock["maps"].items()
                if name.startswith(direction + "-")
            },
        )
        save(root / "joint-results.json", report)
    save("docs/semantic-perception/cycle-7-joint-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(fit=fit, selection=selection, final=final)[a.stage](a.root)
