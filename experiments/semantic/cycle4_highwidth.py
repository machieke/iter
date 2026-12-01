"""Development-selected native 2560D representations and rectangular transfer."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.transfer import PairedMoments, fit_moments

from .cycle3_corpus import nested_order
from .cycle4 import SIZES, scores, training_prototypes, vectors
from .cycle4_corpus import load, save
from .cycle4_fit import Data, basis
from .cycle4_metrics import summary


def select(root):
    root = Path(root)
    rows, inventory = load(root)
    primary = json.loads((root / "selection-lock.json").read_text())
    metadata = {m: json.loads((root / f"pilot-{m}.json").read_text()) for m in range(4)}
    arrays = {m: np.load(meta["array"], mmap_mode="r") for m, meta in metadata.items()}
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    order = train[nested_order([rows[i] for i in train], 0)]
    dev = np.array([i for i, r in enumerate(rows) if r["split"] == "development"])
    dr = [rows[i] for i in dev]
    pid = np.arange(len(rows), len(rows) + len(inventory))
    checkpoint = root / "highwidth-selection-attempts.json"
    report = (
        json.loads(checkpoint.read_text())
        if checkpoint.exists()
        else dict(native={}, transfer={}, sizes={}, final_labels_opened=False)
    )
    primary_views = {
        m: [list(v) for v in metadata[m]["views"]].index(
            primary["selected_views"][str(m)]
        )
        for m in range(3)
    }
    sizes = [n for n in (5000, 25000) if set(order[:n]) <= set(metadata[3]["ids"])]
    if not sizes:
        raise ValueError("At least a complete nested 5k high-width pilot is required")
    report["planned_sizes"] = {
        str(n): "COMPLETED" if n in sizes else "BLOCKED_RESOURCE" for n in (5000, 25000)
    }
    for n in sizes:
        ids = order[:n]
        tr = [rows[i] for i in ids]
        ranked = []
        for view in range(15):
            key = f"{n}:{view}"
            if key not in report["native"]:
                p = vectors(metadata[3], arrays[3], view, pid)
                q = vectors(metadata[3], arrays[3], view, dev)
                tp, _ = training_prototypes(
                    vectors(metadata[3], arrays[3], view, ids), tr, p, inventory
                )
                d, t = (
                    summary(scores(q, p), dr, inventory, True),
                    summary(scores(q, tp), dr, inventory, True),
                )
                report["native"][key] = dict(
                    definitions=d,
                    training_prototypes=t,
                    score=(d["sense_balanced_accuracy"] + t["sense_balanced_accuracy"])
                    / 2,
                )
                save(checkpoint, report)
            ranked.append((report["native"][key]["score"], view))
        top = [v for _, v in sorted(ranked, key=lambda x: (-x[0], x[1]))[:2]]
        objective = {}
        for view in top:
            choices = primary_views | {3: view}
            objective[view] = []
            for a, b in [(a, b) for m in range(3) for a, b in ((3, m), (m, 3))]:
                key = f"{n}:{view}:{a}:{b}"
                if key not in report["transfer"]:
                    x = vectors(metadata[a], arrays[a], choices[a], ids)
                    y = vectors(metadata[b], arrays[b], choices[b], ids)
                    start = time.monotonic()
                    linear, offset, info = fit_moments(
                        PairedMoments.from_arrays(x, y), diagnostics=False
                    )
                    q = (
                        vectors(metadata[a], arrays[a], choices[a], dev) @ linear
                        + offset
                    )
                    p = vectors(metadata[b], arrays[b], choices[b], pid)
                    tp, _ = training_prototypes(y, tr, p, inventory)
                    d, t = (
                        summary(scores(q, p), dr, inventory, True),
                        summary(scores(q, tp), dr, inventory, True),
                    )
                    report["transfer"][key] = dict(
                        definitions=d,
                        training_prototypes=t,
                        score=(
                            d["sense_balanced_accuracy"] + t["sense_balanced_accuracy"]
                        )
                        / 2,
                        seconds=time.monotonic() - start,
                        diagnostics=info,
                    )
                    save(checkpoint, report)
                objective[view].append(report["transfer"][key]["score"])
        selected = max(top, key=lambda v: (np.mean(objective[v]), -v))
        report["sizes"][str(n)] = dict(
            top_views=top,
            selected_index=selected,
            selected_view=metadata[3]["views"][selected],
            mean_scores={str(v): float(np.mean(s)) for v, s in objective.items()},
        )
    report["selected_views"] = {"3": report["sizes"][str(max(sizes))]["selected_view"]}
    report["selection_training_n"] = max(sizes)
    report["primary_selection_id"] = primary["selection_id"]
    report["selection_id"] = "cycle4-highwidth:" + digest(report)
    save(root / "highwidth-selection-lock.json", report)


def fit(root):
    data = Data(root)
    if 3 not in data.meta:
        raise ValueError("Complete native 2560D cache required")
    attempts = []
    for seed in range(3):
        order = data.order(seed)
        for n in SIZES if seed == 0 else (50000,):
            ids = order[:n]
            if not set(ids) <= set(data.meta[3]["ids"]):
                attempts.append(
                    dict(
                        seed=seed,
                        n=n,
                        status="BLOCKED" if seed == 0 else "DEFERRED",
                        reason="Requested observations are absent from the completed native 2560D resource tier; this size/seed has no completed fit",
                    )
                )
                save(data.root / "highwidth-attempts.json", attempts)
                continue
            x = {m: data.value(m, ids) for m in range(4)}
            for a, b in [(a, b) for m in range(3) for a, b in ((3, m), (m, 3))]:
                name = f"highwidth-{a}-{b}-{n}-{seed}"
                if name in data.registry:
                    continue
                start = time.monotonic()
                stats = PairedMoments.from_arrays(x[a], x[b])
                linear, offset, info = fit_moments(stats)
                info["fit_seconds"] = time.monotonic() - start
                data.save_map(
                    name,
                    linear,
                    offset,
                    info,
                    source=a,
                    target=b,
                    kind="highwidth",
                    representation="absolute",
                    n=n,
                    seed=seed,
                    source_query_passes=1,
                    target_query_passes=0,
                    training_hash=digest([data.rows[i]["id"] for i in ids]),
                    independent_families=(a != 0 and b != 0),
                )
                largest_available = max(
                    size
                    for size in SIZES
                    if set(order[:size]) <= set(data.meta[3]["ids"])
                )
                if seed == 0 and n == largest_available:
                    linear, offset, info = fit_moments(
                        stats, ridge=0.01 * np.trace(stats.xx) / x[a].shape[1]
                    )
                    data.save_map(
                        f"highwidth-ridge-{a}-{b}",
                        linear,
                        offset,
                        info,
                        source=a,
                        target=b,
                        kind="highwidth-ridge",
                        representation="absolute",
                        n=n,
                        seed=seed,
                        source_query_passes=1,
                        target_query_passes=0,
                    )
    # Native high-width compression, retaining rectangular rather than invented
    # equal-width coordinates for the 1024D partner.
    available = set(data.meta[3]["ids"])
    ids = np.array([i for i in data.order(0)[:50000] if i in available])
    x = {m: data.value(m, ids) for m in (1, 3)}
    means = {m: x[m].mean(0, dtype=np.float64) for m in x}
    high_cov = PairedMoments.from_arrays(x[3], x[3]).xx
    pc, energy = basis(high_cov)
    random_basis = np.linalg.qr(np.random.default_rng(0).normal(size=(2560, 2560)))[0]
    for kind in ("pca", "random_projection"):
        for dimension in (1536, 2048, 2560):
            projection = {
                1: np.eye(1024),
                3: (pc if kind == "pca" else random_basis)[:, :dimension],
            }
            z = {m: (x[m] - means[m]) @ projection[m] for m in x}
            for a, b in ((3, 1), (1, 3)):
                name = f"high-{kind}-{a}-{b}-{dimension}-{len(ids)}-0"
                if name in data.registry:
                    continue
                linear, offset, info = fit_moments(
                    PairedMoments.from_arrays(z[a], z[b])
                )
                lifted = projection[a] @ linear @ projection[b].T
                translation = means[b] - means[a] @ lifted + offset @ projection[b].T
                info["high_width_training_energy"] = float(
                    np.einsum("ij,ij->", z[3], z[3]) / energy.sum()
                )
                data.save_map(
                    name,
                    lifted,
                    translation,
                    info,
                    source=a,
                    target=b,
                    kind=kind,
                    dimension=dimension,
                    seed=0,
                    n=len(ids),
                    representation="absolute",
                    native_inventory=True,
                    source_query_passes=1,
                    target_query_passes=0,
                )
                np.savez(
                    data.root / "maps" / (name + "-projection.npz"),
                    source=projection[a],
                    target=projection[b],
                    source_mean=means[a],
                    target_mean=means[b],
                    linear=linear,
                    offset=offset,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "fit"])
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    globals()[args.stage](args.root)
