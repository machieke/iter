"""Full-width training-only maps; incomplete exact cells stay explicitly blocked."""

import argparse
import hashlib
import itertools
import json
import time

import numpy as np

from perception.contracts import digest
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_extract import Cache, Data


def fit(root, old_root):
    data = Data(root)
    out = data.root / "maps"
    out.mkdir(exist_ok=True)
    registry_path = data.root / "fit-registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    selections = {
        m: json.loads((data.root / f"selection-{m}.json").read_text())
        for m in range(3)
        if (data.root / f"selection-{m}.json").exists()
    }
    caches = {
        m: Cache(data, m, s["selected"], old_root)
        for m, s in selections.items()
        if s["selected"]
    }
    identities = {(m, c.mode): c.identity for m, c in caches.items()}
    planned = []

    def save_map(
        name,
        x,
        y,
        ids,
        source,
        target,
        source_mode,
        target_mode,
        method="centered",
        seed=0,
        n=None,
    ):
        identity = dict(
            source=source,
            target=target,
            source_mode=source_mode,
            target_mode=target_mode,
            source_space=identities[source, source_mode]["space_id"],
            target_space=identities[target, target_mode]["space_id"],
            training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
            n=n or len(ids),
            seed=seed,
            method=method,
            precision="float64",
        )
        if name in registry:
            if registry[name]["identity"] != identity:
                raise ValueError("Existing fit has incompatible identity")
            return
        started = time.perf_counter()
        rng = np.random.default_rng(seed)
        if method == "shuffled":
            y = y[rng.permutation(len(y))]
        stats = PairedMoments.from_arrays(x, y)
        a, b, info = fit_moments(
            stats,
            centered=method != "uncentered",
            proper=method == "proper",
            scaling="least-squares" if method == "scaled" else "none",
            ridge=1.0 if method == "ridge" else None,
        )
        if method == "random":
            a, _ = np.linalg.qr(rng.normal(size=a.shape))
            b = stats.mean_y - stats.mean_x @ a
            residual = float(
                np.sum(a * (stats.xx @ a))
                + np.trace(stats.yy)
                - 2 * np.sum(a * stats.xy)
            )
            info.update(
                optimization_objective="Seeded random orthogonal negative control; only translation fitted",
                training_rmse=float(
                    np.sqrt(max(0.0, residual) / (stats.n * a.shape[1]))
                ),
                orthogonality_error=float(np.linalg.norm(a.T @ a - np.eye(a.shape[1]))),
                determinant=float(np.linalg.slogdet(a)[0]),
                uniquely_identified=False,
            )
        path = out / (name + ".npz")
        np.savez(path, linear=a, offset=b)
        registry[name] = dict(
            identity=identity,
            diagnostics=info,
            seconds=time.perf_counter() - started,
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            status="COMPLETED",
            source_only_target_query_encodings=0,
        )
        save(registry_path, registry)
        print("FIT", name, registry[name]["seconds"], flush=True)

    for seed in range(3):
        for n in (1000, 5000, 10000, 25000, 50000):
            ids = data.order(seed)[:n].tolist()
            for source, target in itertools.permutations(range(3), 2):
                name = f"primary-{source}-{target}-{n}-{seed}"
                okay = (
                    source in caches
                    and target in caches
                    and caches[source].completed.issuperset(ids)
                    and caches[target].completed.issuperset(ids)
                )
                cell = dict(
                    id=name,
                    source=source,
                    target=target,
                    n=n,
                    seed=seed,
                    status="PLANNED" if okay else "BLOCKED_RESOURCE",
                    reason=None
                    if okay
                    else "Exact nested paired representations incomplete or view ineligible",
                )
                planned.append(cell)
                if not okay:
                    continue
                x, y = caches[source].get(ids), caches[target].get(ids)
                save_map(
                    name,
                    x,
                    y,
                    ids,
                    source,
                    target,
                    caches[source].mode,
                    caches[target].mode,
                    seed=seed,
                    n=n,
                )
                cell["status"] = "COMPLETED"
                if seed == 0 and n == 50000:
                    for method in (
                        "uncentered",
                        "proper",
                        "scaled",
                        "ridge",
                        "random",
                        "shuffled",
                    ):
                        save_map(
                            f"control-{source}-{target}-{method}",
                            x,
                            y,
                            ids,
                            source,
                            target,
                            caches[source].mode,
                            caches[target].mode,
                            method,
                            n=n,
                        )
    # Fixed 5k diagnostic factorial; old causal views cannot enter primary gates.
    ids = data.order(0)[:5000].tolist()
    old = {m: Cache(data, m, "native", old_root) for m in range(3)}
    identities.update({(m, c.mode): c.identity for m, c in old.items()})
    for source, target in itertools.permutations(range(3), 2):
        for source_view, target_view in itertools.product(("old", "new"), repeat=2):
            a = old[source] if source_view == "old" else caches.get(source)
            b = old[target] if target_view == "old" else caches.get(target)
            name = f"factorial-{source}-{target}-{source_view}-{target_view}-5000"
            if (
                a is None
                or b is None
                or not a.completed.issuperset(ids)
                or not b.completed.issuperset(ids)
            ):
                planned.append(
                    dict(
                        id=name,
                        status="BLOCKED_RESOURCE",
                        reason="Exact 5k factorial inputs incomplete",
                    )
                )
                continue
            save_map(
                name,
                a.get(ids),
                b.get(ids),
                ids,
                source,
                target,
                a.mode,
                b.mode,
                n=5000,
            )
            planned.append(dict(id=name, status="COMPLETED", diagnostic_only=True))
    save(data.root / "fit-cells.json", planned)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    a = p.parse_args()
    fit(a.root, a.old_root)
