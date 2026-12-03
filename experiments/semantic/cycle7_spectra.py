"""Training-only spectra of verified cached vectors; no new model forwards."""

import argparse
import itertools
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit
from perception.spectral import Spectrum

from .cycle4_corpus import save
from .cycle5_extract import Cache, Data
from .cycle6_extract import MODES
from .cycle6_extract import Data as FewsData


def grouped_mean_interval(values, rows, key):
    groups = defaultdict(list)
    for value, row in zip(values, rows):
        groups[row.get(key, row["id"])].append(float(value))
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(7)
    samples = []
    for _ in range(2000):
        i = rng.integers(len(sums), size=len(sums))
        samples.append(sums[i].sum() / counts[i].sum())
    return dict(
        mean=float(np.mean(values)),
        interval95=np.quantile(samples, [0.025, 0.975]).tolist(),
        groups=len(groups),
    )


def geometry(x, rows, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(x), size=min(512, len(x)), replace=False)
    z = unit(np.asarray(x[ids], float))
    scores = z @ z.T
    np.fill_diagonal(scores, -np.inf)
    neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    hubs = np.bincount(neighbors.ravel(), minlength=len(ids))
    finite = scores[np.isfinite(scores)]
    norms = np.linalg.norm(x, axis=1)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[
            row.get("expression", row.get("lemma", row.get("surface", row["id"])))
        ].append(i)
    within = sum(float(np.sum((x[v] - x[v].mean(0)) ** 2)) for v in groups.values())
    total = float(np.sum((x - x.mean(0)) ** 2))
    return (
        dict(
            norm_quantiles=np.quantile(norms, [0, 0.05, 0.5, 0.95, 1]).tolist(),
            norm_uncertainty={
                k: grouped_mean_interval(norms, rows, k)
                for k in ("document", "expression")
            },
            sample_cosine_mean=float(finite.mean()),
            sample_cosine_sd=float(finite.std()),
            within_expression_fraction=within / total if total else None,
            between_expression_fraction=1 - within / total if total else None,
            hubness=dict(
                sample=len(ids),
                k=10,
                maximum_indegree=int(hubs.max()),
                variance=float(hubs.var()),
            ),
            sample_ids_hash=digest([rows[i]["id"] for i in ids]),
        ),
        neighbors,
    )


def run(root):
    root = Path(root)
    data = Data(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    output = dict(
        scope="Exploratory training-only cached geometry; no final labels",
        precision="float64",
        models={},
        cross_covariance={},
        separate_query_prototype={},
        seconds=0,
    )
    started = time.monotonic()
    for n, seed in itertools.product((5000, 10000), (0, 1, 2)):
        ids = data.order(seed)[:n].tolist()
        if len(ids) != n:
            raise ValueError("Exact registered sample unavailable")
        vectors = {m: np.asarray(c.get(ids), float) for m, c in caches.items()}
        neighbors = {}
        for m, x in vectors.items():
            name = f"spectra-{m}-{n}-{seed}"
            spectral = Spectrum.fit(x)
            geo, neighbors[m] = geometry(x, [data.rows[i] for i in ids], seed)
            output["models"][name] = dict(
                **spectral.diagnostics(),
                geometry=geo,
                model=m,
                n=n,
                seed=seed,
                training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
                space_id=caches[m].identity["space_id"],
            )
            path = root / "spectra" / (name + ".npz")
            path.parent.mkdir(exist_ok=True)
            np.savez(
                path,
                mean=spectral.mean,
                values=spectral.values,
                basis=spectral.basis,
                count=n,
            )
            print(name, flush=True)
        for a, b in itertools.combinations(range(3), 2):
            x, y = vectors[a], vectors[b]
            singular = np.linalg.svd(
                (x - x.mean(0)).T @ (y - y.mean(0)) / (n - 1), compute_uv=False
            )
            p = singular / singular.sum()
            output["cross_covariance"][f"{a}-{b}-{n}-{seed}"] = dict(
                singular_values=singular.tolist(),
                rank={
                    str(t): int(np.sum(singular > singular[0] * t))
                    for t in (1e-6, 1e-8, 1e-10)
                },
                effective_rank=float(
                    np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300))))
                ),
                participation_ratio=float(1 / np.sum(p * p)),
                condition=float(singular[0] / max(singular[-1], 1e-300)),
                neighborhood_overlap=float(
                    np.mean(
                        [
                            len(set(u) & set(v)) / 10
                            for u, v in zip(neighbors[a], neighbors[b])
                        ]
                    )
                ),
            )
        save(root / "spectral-diagnostics.json", output)
    fews = FewsData(".semantic/cycle-6")
    expressions = {r["expression"] for r in fews.rows if r["split"] == "train"}
    subsets = dict(
        query=[i for i, r in enumerate(fews.rows) if r["split"] == "train"],
        prototype=[
            len(fews.rows) + i
            for i, p in enumerate(fews.inventory)
            if any(a in expressions for a in p["aliases"])
        ],
    )
    for m in range(3):
        cache = Cache(fews, m, MODES[m])
        for kind, ids in subsets.items():
            x = np.asarray(cache.get(ids), float)
            spec = Spectrum.fit(x)
            output["separate_query_prototype"][f"{m}-{kind}"] = dict(
                **spec.diagnostics(),
                space_id=cache.identity["space_id"],
                input_ids_hash=digest([fews.items[i]["id"] for i in ids]),
            )
    output["seconds"] = time.monotonic() - started
    save(root / "spectral-diagnostics.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    run(p.parse_args().root)
