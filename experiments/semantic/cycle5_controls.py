"""Representative training-only compression, affine paths and precision checks."""

import argparse
import hashlib
import itertools
import json
import time

import numpy as np

from perception.contracts import digest
from perception.representations import unit
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_calibrate import features, policies, predict
from .cycle5_evaluate import final_data
from .cycle5_extract import Cache, Data
from .cycle5_metrics import cosine, labeled, paired, ranks, summarize


def caches(data, models=(0, 1, 2)):
    return {
        m: Cache(
            data,
            m,
            json.loads((data.root / f"selection-{m}.json").read_text())["selected"],
        )
        for m in models
    }


def path_cost(query, first, second, direct, linear, offset):
    """Compute-only reporting extension; inputs are cached calibration vectors."""
    report = {}
    for size in (1, 16, 256):
        values = query[:size]
        methods = {
            "direct": lambda: values @ direct["linear"] + direct["offset"],
            "precomposed": lambda: values @ linear + offset,
            "two_hop": lambda: (
                (values @ first["linear"] + first["offset"]) @ second["linear"]
                + second["offset"]
            ),
        }
        timings = {name: [] for name in methods}
        for operation in methods.values():
            operation()
        names = list(methods)
        for repetition in range(20):
            # Rotate measurement order; no method or route selection follows.
            shift = repetition % len(names)
            for name in names[shift:] + names[:shift]:
                started = time.perf_counter()
                methods[name]()
                timings[name].append(time.perf_counter() - started)
        report[str(size)] = {
            name: dict(
                p50_seconds=float(np.quantile(times, 0.5)),
                p95_seconds=float(np.quantile(times, 0.95)),
                vectors_per_second=float(size / np.mean(times)),
            )
            for name, times in timings.items()
        }
    return dict(
        batches=report,
        repetitions=20,
        warm=True,
        scope="Post-lock timing report extension on cached calibration vectors; excludes encoding, retrieval and map loading; concurrent CPU workload",
        routing_selected=False,
    )


def fit(root):
    data = Data(root)
    c = caches(data, (1, 2))
    ids = data.order(0)[:5000].tolist()
    x, y = c[1].get(ids).astype(float), c[2].get(ids).astype(float)
    mx, my = x.mean(0), y.mean(0)
    x -= mx
    y -= my
    _, px = np.linalg.eigh(x.T @ x)
    _, py = np.linalg.eigh(y.T @ y)
    px = px[:, ::-1]
    py = py[:, ::-1]
    rng = np.random.default_rng(5)
    rx, _ = np.linalg.qr(rng.normal(size=(1024, 1024)))
    ry, _ = np.linalg.qr(rng.normal(size=(1024, 1024)))
    out = data.root / "compression"
    out.mkdir(exist_ok=True)
    report = {}
    for kind in ("pca", "random"):
        for width in (16, 128, 512, 768):
            a, b = (
                (px[:, :width], py[:, :width])
                if kind == "pca"
                else (rx[:, :width], ry[:, :width])
            )
            linear, offset, info = fit_moments(PairedMoments.from_arrays(x @ a, y @ b))
            path = out / f"{kind}-{width}.npz"
            np.savez(
                path,
                source_projection=a,
                target_projection=b,
                source_mean=mx,
                target_mean=my,
                linear=linear,
                offset=offset,
            )
            report[f"{kind}-{width}"] = dict(
                path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                width=width,
                kind=kind,
                source=1,
                target=2,
                n=5000,
                seed=0,
                diagnostics=info,
                source_space=c[1].identity["space_id"],
                target_space=c[2].identity["space_id"],
                training_hash=digest([data.rows[i]["id"] for i in ids]),
                training_only_projection=True,
                source_query_encoders=1,
                target_query_encoders=0,
            )
    save(data.root / "compression-fits.json", report)


def performance(root):
    data = Data(root)
    c = caches(data, (1, 2))
    ids = data.split("development")
    q = c[1].get(ids)
    p = c[2].get(range(len(data.rows), len(data.items)))
    params = np.load(data.root / "maps/primary-1-2-5000-0.npz")
    a, b = params["linear"], params["offset"]
    reference = q.astype(float) @ a + b
    reduced = q.astype(np.float32) @ a.astype(np.float32) + b.astype(np.float32)
    s64 = cosine(reference, p)
    s32 = unit(reduced) @ unit(p.astype(np.float32)).T
    rows = labeled([data.rows[i] for i in ids], data.inventory)
    r64 = ranks(s64, rows, data.inventory)
    r32 = ranks(s32, rows, data.inventory)
    cal = (
        json.loads((data.root / "calibration-2.json").read_text())
        if (data.root / "calibration-2.json").exists()
        else None
    )
    report = dict(
        source=1,
        target=2,
        n=5000,
        split="development",
        query_rows=len(ids),
        max_vector_error=float(np.max(abs(reference - reduced))),
        max_score_error=float(np.max(abs(s64 - s32))),
        argmax_changes=int(np.sum(r64["best"] != r32["best"])),
        rank_changes=int(
            np.sum(r64["ranks"][r64["known"]] != r32["ranks"][r32["known"]])
        ),
        tolerances=dict(
            vector=1e-4,
            score=1e-6,
            posterior=1e-6,
            argmax_changes=0,
            decision_changes=0,
        ),
        precision_reference="FP64 affine application and cosine; no production precision change",
    )
    if cal:
        x64, _, _ = features(s64, rows, data.aliases)
        x32, _, _ = features(s32, rows, data.aliases)
        name = cal["selected_policy"]
        u64 = policies(x64, cal["unknown_fit"])[name]
        u32 = policies(x32, cal["unknown_fit"])[name]
        c64 = predict(cal["correctness_fit"], x64)
        c32 = predict(cal["correctness_fit"], x32)
        t = cal["policies"][name]
        decision64 = (u64 >= t["unknown_threshold"]).astype(int) * 2 + (
            c64 >= t["known_threshold"]
        ).astype(int)
        decision32 = (u32 >= t["unknown_threshold"]).astype(int) * 2 + (
            c32 >= t["known_threshold"]
        ).astype(int)
        report.update(
            max_unknown_probability_error=float(np.max(abs(u64 - u32))),
            max_correctness_probability_error=float(np.max(abs(c64 - c32))),
            decision_changes=int(np.sum(decision64 != decision32)),
            probability_scope="Frozen target-native calibration used as a numerical comparator, not transfer recalibration",
        )
    timings = {}
    for size in (1, 16, 256, 1024):
        values = q[:size].astype(float)
        times = []
        for _ in range(20):
            before = time.perf_counter()
            values @ a + b
            times.append(time.perf_counter() - before)
        timings[str(size)] = dict(
            p50=float(np.quantile(times, 0.5)),
            p95=float(np.quantile(times, 0.95)),
            vectors_per_second=size / np.mean(times),
        )
    report["batched_transform"] = timings
    report["fp32_eligible"] = bool(
        report["max_vector_error"] <= 1e-4
        and report["max_score_error"] <= 1e-6
        and report["argmax_changes"] == 0
        and report.get("decision_changes", 1) == 0
        and report.get("max_unknown_probability_error", 1) <= 1e-6
        and report.get("max_correctness_probability_error", 1) <= 1e-6
    )
    report["fp64_retained"] = True
    save(data.root / "numerical-performance.json", report)


def evaluate(root):
    data, ids, rows, selection, _ = final_data(root)
    c = caches(data)
    pi = range(len(data.rows), len(data.items))
    native_scores = {m: cosine(cache.get(ids), cache.get(pi)) for m, cache in c.items()}
    report = dict(
        compression={}, paths={}, fusion={}, identity={}, routing_enabled=False
    )
    for m in c:
        q = c[m].get(ids).astype(float)
        identity_error = float(np.max(abs(q @ np.eye(q.shape[1]) - q)))
        report["identity"][str(m)] = dict(
            space_id=c[m].identity["space_id"],
            maximum_error=identity_error,
            interpretation="Exact compatible-space identity only; no cross-model identity claim",
        )
    for name, item in json.loads(
        (data.root / "compression-fits.json").read_text()
    ).items():
        from pathlib import Path

        if (
            hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Compression artifact checksum mismatch")
        z = np.load(item["path"])
        x = (c[1].get(ids) - z["source_mean"]) @ z["source_projection"]
        target = (c[2].get(ids) - z["target_mean"]) @ z["target_projection"]
        p = (c[2].get(pi) - z["target_mean"]) @ z["target_projection"]
        pred = x @ z["linear"] + z["offset"]
        values = cosine(pred, p)
        native = cosine(target, p)
        report["compression"][name] = dict(
            identity=item,
            transfer=summarize(values, rows, data.inventory),
            target_native_compressed=summarize(native, rows, data.inventory),
            comparison=paired(
                ranks(values, rows, data.inventory)["mrr"],
                ranks(native, rows, data.inventory)["mrr"],
                rows,
            ),
        )
    registry = json.loads((data.root / "fit-registry.json").read_text())
    available = []
    for n in (1000, 5000, 10000, 25000, 50000):
        if all(
            f"primary-{a}-{b}-{n}-0" in registry
            for a, b in itertools.permutations(range(3), 2)
        ):
            available.append(n)
    n = max(available) if available else None
    if n:
        for a, b, d in itertools.permutations(range(3), 3):
            first, second, direct = [
                dict(np.load(registry[f"primary-{source}-{target}-{n}-0"]["path"]))
                for source, target in ((a, b), (b, d), (a, d))
            ]
            compose_start = time.perf_counter()
            linear = first["linear"] @ second["linear"]
            offset = first["offset"] @ second["linear"] + second["offset"]
            compose_seconds = time.perf_counter() - compose_start
            q = c[a].get(ids).astype(float)
            composed = q @ linear + offset
            sequential = (q @ first["linear"] + first["offset"]) @ second[
                "linear"
            ] + second["offset"]
            direct_q = q @ direct["linear"] + direct["offset"]
            sv = np.linalg.svd(linear, compute_uv=False)
            values = cosine(composed, c[d].get(pi))
            direct_scores = cosine(direct_q, c[d].get(pi))
            report["paths"][f"{a}-{b}-{d}"] = dict(
                n=n,
                source_query_encoders=1,
                target_query_encoders=0,
                max_composition_error=float(np.max(abs(composed - sequential))),
                functional_rmse_against_direct=float(
                    np.sqrt(np.mean((composed - direct_q) ** 2))
                ),
                rank=int((sv > sv[0] * 1e-10).sum()),
                metrics=summarize(values, rows, data.inventory),
                comparison_to_direct=paired(
                    ranks(values, rows, data.inventory)["mrr"],
                    ranks(direct_scores, rows, data.inventory)["mrr"],
                    rows,
                ),
                canonical_route=b == selection["canonical_anchor"],
                offset_composed=True,
                composition_once_seconds=compose_seconds,
                transform_cost=path_cost(
                    c[a].get(data.split("calibration")[:256]).astype(float),
                    first,
                    second,
                    direct,
                    linear,
                    offset,
                ),
            )
        for a, b in itertools.permutations(range(3), 2):
            map_data = np.load(registry[f"primary-{a}-{b}-{n}-0"]["path"])
            transferred = cosine(
                c[a].get(ids) @ map_data["linear"] + map_data["offset"], c[b].get(pi)
            )
            report["fusion"][f"{a}-{b}-one-query"] = dict(
                query_encoders=1,
                n=n,
                metrics=summarize(
                    0.5 * native_scores[a] + 0.5 * transferred, rows, data.inventory
                ),
                calibrated_probability=False,
            )
            report["fusion"][f"{a}-{b}-two-query"] = dict(
                query_encoders=2,
                metrics=summarize(
                    0.5 * native_scores[a] + 0.5 * native_scores[b],
                    rows,
                    data.inventory,
                ),
                calibrated_probability=False,
            )
    report["fusion"]["three-query"] = dict(
        query_encoders=3,
        metrics=summarize(sum(native_scores.values()) / 3, rows, data.inventory),
        calibrated_probability=False,
    )
    save(data.root / "control-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--phase", choices=["fit", "performance", "evaluate"], required=True)
    a = p.parse_args()
    globals()[a.phase](a.root)
