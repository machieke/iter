"""Locked Cycle 3 layer selection, scaling and functional transfer evaluation."""

from __future__ import annotations

import argparse
import itertools
import json
import resource
import time
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry, normalize
from perception.contracts import SemanticSpace, digest
from perception.transfer import PairedMoments, affine_transformation, fit_moments

from .cycle3_corpus import nested_order
from .cycle3_extract import VIEWS, load_rows
from .cycle3_metrics import (
    fit_temperature,
    paired_interval,
    probabilities,
    probability_summary,
    rank_summary,
    retrieval_rows,
)

PAIRS = list(itertools.permutations(range(3), 2))
DIMENSIONS = (16, 32, 64, 128, 256, 512, 768)
SIZES = (1000, 5000, 10000, 25000, 50000)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load(root):
    root = Path(root)
    rows, inventory = load_rows(root)
    meta = [json.loads((root / f"model-{i}.json").read_text()) for i in range(3)]
    arrays = [np.load(m["array"], mmap_mode="r", allow_pickle=False) for m in meta]
    valid = np.logical_and.reduce([np.isfinite(a[0]).all(1) for a in arrays])
    if not valid[len(rows) :].all():
        raise ValueError(
            "Missing inventory representation; do not silently change inventory"
        )
    train = np.array(
        [i for i, r in enumerate(rows) if r["split"] == "train" and valid[i]]
    )
    return root, rows, inventory, meta, arrays, train


def select(root):
    root, rows, inventory, meta, arrays, train = load(root)
    train_rows = [rows[i] for i in train]
    chosen = train[nested_order(train_rows, 0)[:1000]]
    dev = np.array([i for i, r in enumerate(rows) if r["split"] == "development"])
    dev_rows = [rows[i] for i in dev]
    center = []
    training = []
    for array in arrays:
        values = np.asarray(array[:10, chosen, :], dtype=float)
        center.append(values.mean(1))
        training.append(values - values.mean(1, keepdims=True))
    tables = {}
    started = time.monotonic()
    checkpoint = root / "selection-attempts.json"
    if checkpoint.exists():
        tables = json.loads(checkpoint.read_text())
    for source, target in PAIRS:
        key = f"{source}->{target}"
        table = tables.setdefault(key, {})
        for sv in range(10):
            for tv in range(10):
                entry = f"{sv},{tv}"
                if entry in table:
                    continue
                x, y = training[source][sv], training[target][tv]
                u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
                rotation = u @ vt
                query = (
                    np.asarray(arrays[source][sv, dev, :]) - center[source][sv]
                ) @ rotation + center[target][tv]
                scores = (
                    normalize(query) @ normalize(arrays[target][tv, len(rows) :, :]).T
                )
                table[entry] = {
                    "ungated": rank_summary(scores, dev_rows, inventory),
                    "gated": rank_summary(scores, dev_rows, inventory, True),
                    "paired_cosine": float(
                        np.mean(
                            np.sum(
                                normalize(query)
                                * normalize(arrays[target][tv, dev, :]),
                                axis=1,
                            )
                        )
                    ),
                }
            save(checkpoint, tables)
            print("Layer selection", key, "source view", sv, flush=True)

    def coordinate(metric):
        selected = [8, 8, 8]

        def score(views):
            values = []
            for a, b in PAIRS:
                cell = tables[f"{a}->{b}"][f"{views[a]},{views[b]}"]
                values.append(
                    cell["paired_cosine"]
                    if metric == "geometry"
                    else cell["ungated"]["known_mrr"]
                )
            gated = np.mean(
                [
                    tables[f"{a}->{b}"][f"{views[a]},{views[b]}"]["gated"][
                        "known_accuracy"
                    ]
                    for a, b in PAIRS
                ]
            )
            return float(np.mean(values)), float(gated)

        for _ in range(3):
            before = selected[:]
            for model in range(3):
                attempts = []
                for view in range(10):
                    proposal = selected[:]
                    proposal[model] = view
                    primary, secondary = score(proposal)
                    attempts.append(
                        (-primary, -secondary, VIEWS[view][0], VIEWS[view][1], view)
                    )
                selected[model] = min(attempts)[-1]
            if selected == before:
                break
        return selected, score(selected)

    selected, objective = coordinate("functional")
    geometry, geo_objective = coordinate("geometry")
    result = {
        "selected_views": selected,
        "selected_representations": [VIEWS[v] for v in selected],
        "geometry_selected_views": geometry,
        "geometry_objective": geo_objective,
        "selection_objective": objective,
        "training_ids_hash": digest([rows[i]["id"] for i in chosen]),
        "development_ids_hash": digest([r["id"] for r in dev_rows]),
        "model_cache_keys": [m["cache_key"] for m in meta],
        "noninferiority_mrr_margin": 0.05,
        "tables": tables,
        "seconds": time.monotonic() - started,
    }
    result["selection_id"] = digest({k: v for k, v in result.items() if k != "seconds"})
    save(root / "selection-lock.json", result)
    print("Selected", result["selected_representations"], flush=True)


def projected_stats(stats, bx, by):
    return PairedMoments(
        stats.n,
        np.zeros(bx.shape[1]),
        np.zeros(by.shape[1]),
        bx.T @ stats.xx @ bx,
        by.T @ stats.yy @ by,
        bx.T @ stats.xy @ by,
    )


def basis(covariance):
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(-values, kind="stable")
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    pivots = np.argmax(abs(vectors), axis=0)
    vectors *= np.where(vectors[pivots, np.arange(len(pivots))] < 0, -1.0, 1.0)
    return values, vectors


def compact_diagnostics(info):
    return {
        k: (
            {a: b for a, b in v.items() if a != "spectrum"}
            if isinstance(v, dict)
            else v
        )
        for k, v in info.items()
    }


def mean_neighbor_overlap(a, b, k=10):
    # Bounded deterministic geometry diagnostic, not a functional endpoint.
    a, b = normalize(a[:256]), normalize(b[:256])
    n = len(a)
    k = min(k, n - 1)
    if k < 1:
        return None
    sa, sb = a @ a.T, b @ b.T
    np.fill_diagonal(sa, -np.inf)
    np.fill_diagonal(sb, -np.inf)
    ia = np.argsort(-sa, axis=1)[:, :k]
    ib = np.argsort(-sb, axis=1)[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ia, ib)]))


def evaluate(root):
    root, rows, inventory, meta, arrays, train = load(root)
    lock = json.loads((root / "selection-lock.json").read_text())
    if lock["model_cache_keys"] != [m["cache_key"] for m in meta]:
        raise ValueError("Selection cache mismatch")
    selected = lock["selected_views"]
    all_ids = np.array([i for i, r in enumerate(rows) if r["split"] != "train"])
    query_rows = [rows[i] for i in all_ids]
    partition = {
        s: np.array([i for i, r in enumerate(query_rows) if r["split"] == s])
        for s in ("development", "calibration", "evaluation")
    }
    final_rows = [query_rows[i] for i in partition["evaluation"]]
    dev_rows = [query_rows[i] for i in partition["development"]]
    q = [np.asarray(a[v, all_ids, :], dtype=float) for a, v in zip(arrays, selected)]
    p = [
        np.asarray(a[v, len(rows) :, :], dtype=float) for a, v in zip(arrays, selected)
    ]
    full = [np.asarray(a[v, train, :], dtype=float) for a, v in zip(arrays, selected)]
    native = [normalize(x) @ normalize(y).T for x, y in zip(q, p)]
    scores_dir = root / "scores"
    scores_dir.mkdir(exist_ok=True)
    methods = {}
    curves = []
    selected_maps = {}
    started = time.monotonic()

    def keep(name, scores, passes, details):
        np.save(
            scores_dir / (name + ".npy"),
            np.asarray(scores, dtype=np.float32),
            allow_pickle=False,
        )
        methods[name] = {"query_encoder_count": passes, **details}

    for i in range(3):
        keep(f"native-{i}", native[i], 1, {"kind": "native", "model": i})
    keep("native-fusion", np.mean(native, axis=0), 3, {"kind": "score-fusion"})
    keep("lexical-prior", np.zeros_like(native[0]), 0, {"kind": "uniform-prior"})
    train_rows = [rows[i] for i in train]
    run_attempts = []
    seed_zero_maps = {}
    primary_n = max(n for n in SIZES if n <= len(train))
    for seed in range(3):
        order = nested_order(train_rows, seed)
        for n in SIZES:
            if n > len(order):
                run_attempts.append(
                    {
                        "seed": seed,
                        "n": n,
                        "status": "blocked",
                        "reason": "insufficient eligible observations",
                    }
                )
                continue
            begin = time.monotonic()
            indices = order[:n]
            x = [a[indices] for a in full]
            centers = [a.mean(0) for a in x]
            centered = [a - c for a, c in zip(x, centers)]
            covariance = [a.T @ a for a in centered]
            pc = [basis(c) for c in covariance]
            paired = {}
            for a, b in PAIRS:
                if (b, a) in paired:
                    s = paired[b, a]
                    paired[a, b] = PairedMoments(
                        n, s.mean_y, s.mean_x, s.yy, s.xx, s.xy.T
                    )
                else:
                    paired[a, b] = PairedMoments(
                        n,
                        centers[a],
                        centers[b],
                        covariance[a],
                        covariance[b],
                        centered[a].T @ centered[b],
                    )
            sampling = {
                "seed": seed,
                "n": n,
                "documents": len({train_rows[i]["document"] for i in indices}),
                "contexts": len({train_rows[i]["context_id"] for i in indices}),
                "training_hash": digest([train_rows[i]["id"] for i in indices]),
            }
            for dimension in DIMENSIONS:
                projected_q = []
                projected_p = []
                energy = []
                pca_scores = []
                for i in range(3):
                    if dimension == 768:
                        projected_q.append(q[i])
                        projected_p.append(p[i])
                        pca_scores.append(native[i])
                        energy.append(
                            {
                                "training": 1.0,
                                "heldout": 1.0,
                                "neighborhood_overlap": 1.0,
                            }
                        )
                    else:
                        vectors = pc[i][1][:, :dimension]
                        query = (q[i] - centers[i]) @ vectors
                        proto = (p[i] - centers[i]) @ vectors
                        projected_q.append(query)
                        projected_p.append(proto)
                        pca_scores.append(normalize(query) @ normalize(proto).T)
                        h = partition["evaluation"]
                        energy.append(
                            {
                                "training": float(
                                    pc[i][0][:dimension].sum() / pc[i][0].sum()
                                ),
                                "heldout": float(
                                    np.sum(query[h] ** 2)
                                    / np.sum((q[i][h] - centers[i]) ** 2)
                                ),
                                "neighborhood_overlap": mean_neighbor_overlap(
                                    q[i][h], query[h]
                                ),
                            }
                        )
                aligned_scores = {}
                for a, b in PAIRS:
                    fit_started = time.monotonic()
                    stats = (
                        paired[a, b]
                        if dimension == 768
                        else projected_stats(
                            paired[a, b],
                            pc[a][1][:, :dimension],
                            pc[b][1][:, :dimension],
                        )
                    )
                    matrix, offset, info = fit_moments(stats)
                    if dimension == 768:
                        if seed == 0:
                            seed_zero_maps[n, a, b] = (matrix.copy(), offset.copy())
                        reference_matrix, reference_offset = seed_zero_maps[n, a, b]
                        info["matrix_relative_difference_from_seed_zero"] = float(
                            np.linalg.norm(matrix - reference_matrix)
                            / np.linalg.norm(reference_matrix)
                        )
                        info["offset_difference_from_seed_zero"] = float(
                            np.linalg.norm(offset - reference_offset)
                        )
                    info["fit_seconds"] = time.monotonic() - fit_started
                    transformed = projected_q[a] @ matrix + offset
                    scores = normalize(transformed) @ normalize(projected_p[b]).T
                    h = partition["evaluation"]
                    summary = rank_summary(scores[h], final_rows, inventory)
                    each = retrieval_rows(scores[h], final_rows, inventory)
                    baseline = retrieval_rows(native[b][h], final_rows, inventory)
                    curve = {
                        **sampling,
                        "dimension": dimension,
                        "pair": [a, b],
                        "ungated": summary,
                        "gated": rank_summary(scores[h], final_rows, inventory, True),
                        "energy": energy,
                        "independent_pca_source": rank_summary(
                            pca_scores[a][h], final_rows, inventory
                        ),
                        "diagnostics": compact_diagnostics(info),
                        "mrr_vs_target_native": paired_interval(
                            each["mrr"],
                            baseline["mrr"],
                            [r["document"] for r in final_rows],
                        ),
                    }
                    curves.append(curve)
                    if seed == 0 and n == primary_n:
                        keep(
                            f"transfer-d{dimension}-{a}-{b}",
                            scores,
                            1,
                            {
                                "kind": "orthogonal-transfer",
                                "source": a,
                                "target": b,
                                "dimension": dimension,
                                "training": sampling,
                            },
                        )
                        aligned_scores[a, b] = scores
                        if dimension == 768:
                            selected_maps[a, b] = (matrix, offset, info)
                            spectra_path = root / f"spectra-{a}-{b}.npz"
                            np.savez_compressed(
                                spectra_path,
                                **{
                                    k: info[k]["spectrum"]
                                    for k in (
                                        "source_covariance",
                                        "target_covariance",
                                        "cross_covariance",
                                    )
                                },
                            )
                    del scores
                if seed == 0 and n == primary_n:
                    keep(
                        f"pca-fusion-d{dimension}",
                        np.mean(pca_scores, axis=0),
                        3,
                        {"kind": "independent-pca-fusion", "dimension": dimension},
                    )
                    for i in range(3):
                        keep(
                            f"pca-native-d{dimension}-{i}",
                            pca_scores[i],
                            1,
                            {
                                "kind": "independent-pca",
                                "dimension": dimension,
                                "model": i,
                            },
                        )
                    for target in range(3):
                        keep(
                            f"aligned-fusion-d{dimension}-{target}",
                            np.mean(
                                [pca_scores[target]]
                                + [
                                    aligned_scores[a, target]
                                    for a in range(3)
                                    if a != target
                                ],
                                axis=0,
                            ),
                            3,
                            {
                                "kind": "aligned-fusion",
                                "dimension": dimension,
                                "target": target,
                            },
                        )
                print("Sweep", seed, n, dimension, flush=True)
            run_attempts.append(
                {**sampling, "status": "completed", "seconds": time.monotonic() - begin}
            )
            save(
                root / "sweep-progress.json",
                {"curves": curves, "attempts": run_attempts},
            )
    # Primary full-width controls, including fixed seed random/shuffled fits.
    indices = nested_order(train_rows, 0)[:primary_n]
    x = [a[indices] for a in full]
    train_hash = digest([train_rows[i]["id"] for i in indices])
    registry = TransformationRegistry(root / "transforms")
    transforms = {}
    controls = []
    for a, b in PAIRS:
        stats = PairedMoments.from_arrays(x[a], x[b])
        variants = {
            "uncentered": dict(centered=False),
            "proper": dict(proper=True),
            "norm-scale": dict(scaling="norm"),
            "least-squares-scale": dict(scaling="least-squares"),
            "ridge": dict(ridge=0.01 * np.trace(stats.xx) / 768),
        }
        for name, options in variants.items():
            m, o, info = fit_moments(stats, **options)
            keep(
                f"{name}-{a}-{b}",
                normalize(q[a] @ m + o) @ normalize(p[b]).T,
                1,
                {"kind": name, "source": a, "target": b},
            )
            controls.append(
                {"name": name, "pair": [a, b], "diagnostics": compact_diagnostics(info)}
            )
        keep(
            f"identity-{a}-{b}",
            normalize(q[a]) @ normalize(p[b]).T,
            1,
            {"kind": "identity", "source": a, "target": b},
        )
        for seed in range(3):
            rng = np.random.default_rng(seed)
            rotation = np.linalg.qr(rng.normal(size=(768, 768)))[0]
            # QR's deterministic diagonal sign correction gives a Haar orthogonal draw.
            gaussian = np.random.default_rng(seed).normal(size=(768, 768))
            rotation, triangular = np.linalg.qr(gaussian)
            rotation *= np.sign(np.diag(triangular))[None, :]
            offset = stats.mean_y - stats.mean_x @ rotation
            keep(
                f"random-s{seed}-{a}-{b}",
                normalize(q[a] @ rotation + offset) @ normalize(p[b]).T,
                1,
                {"kind": "random", "source": a, "target": b, "seed": seed},
            )
            shuffled = PairedMoments.from_arrays(
                x[a], x[b][rng.permutation(len(indices))]
            )
            m, o, info = fit_moments(shuffled)
            keep(
                f"shuffled-s{seed}-{a}-{b}",
                normalize(q[a] @ m + o) @ normalize(p[b]).T,
                1,
                {"kind": "shuffled", "source": a, "target": b, "seed": seed},
            )
        m, o, info = selected_maps[a, b]
        source = SemanticSpace(**meta[a]["spaces"][selected[a]]).space_id
        target = SemanticSpace(**meta[b]["spaces"][selected[b]]).space_id
        transform = affine_transformation(
            m,
            o,
            source,
            target,
            train_hash,
            "cycle3-centered-full-width",
            {k: v for k, v in compact_diagnostics(info).items() if k != "fit_seconds"},
        )
        transforms[f"{a}->{b}"] = registry.register(transform)
    # Complete-path validation precedes final path scoring and uses dev only.
    paths = []
    cycles = []
    h = partition["evaluation"]
    dv = partition["development"]
    for a, b in PAIRS:
        middle = next(i for i in range(3) if i not in (a, b))
        ab, ao, _ = selected_maps[a, middle]
        bc, bo, _ = selected_maps[middle, b]
        direct, do, _ = selected_maps[a, b]
        m, o = ab @ bc, ao @ bc + bo
        indirect = normalize(q[a] @ m + o) @ normalize(p[b]).T
        direct_scores = normalize(q[a] @ direct + do) @ normalize(p[b]).T
        development_direct = rank_summary(direct_scores[dv], dev_rows, inventory)[
            "known_mrr"
        ]
        development_indirect = rank_summary(indirect[dv], dev_rows, inventory)[
            "known_mrr"
        ]
        selected_path = (
            [a, b] if development_direct >= development_indirect else [a, middle, b]
        )
        keep(
            f"path-{a}-{middle}-{b}",
            indirect,
            1,
            {"kind": "two-hop", "source": a, "target": b, "path": [a, middle, b]},
        )
        keep(
            f"routed-{a}-{b}",
            direct_scores if len(selected_path) == 2 else indirect,
            1,
            {
                "kind": "development-path",
                "path": selected_path,
                "source": a,
                "target": b,
            },
        )
        dr = retrieval_rows(direct_scores[h], final_rows, inventory)
        ir = retrieval_rows(indirect[h], final_rows, inventory)
        paths.append(
            {
                "source": a,
                "target": b,
                "middle": middle,
                "selected_path": selected_path,
                "development_direct_mrr": development_direct,
                "development_indirect_mrr": development_indirect,
                "matrix_relative_error": float(
                    np.linalg.norm(m - direct) / np.linalg.norm(direct)
                ),
                "offset_error": float(np.linalg.norm(o - do)),
                "heldout_output_rmse": float(
                    np.sqrt(np.mean((q[a][h] @ m + o - q[a][h] @ direct - do) ** 2))
                ),
                "direct": rank_summary(direct_scores[h], final_rows, inventory),
                "indirect": rank_summary(indirect[h], final_rows, inventory),
                "paired_mrr": paired_interval(
                    ir["mrr"], dr["mrr"], [r["document"] for r in final_rows]
                ),
            }
        )
        back, back_offset, _ = selected_maps[b, a]
        for label, cm, co in [
            ("two-edge", direct @ back, do @ back + back_offset),
            ("triangle", m @ back, o @ back + back_offset),
        ]:
            cycles.append(
                {
                    "path": [a, b, a] if label == "two-edge" else [a, middle, b, a],
                    "matrix_error": float(np.linalg.norm(cm - np.eye(768))),
                    "offset_error": float(np.linalg.norm(co)),
                    "output_rmse": float(
                        np.sqrt(np.mean((q[a][h] @ cm + co - q[a][h]) ** 2))
                    ),
                    "functional": rank_summary(
                        (normalize(q[a][h] @ cm + co) @ normalize(p[a]).T),
                        final_rows,
                        inventory,
                    ),
                }
            )
    # Generalized Procrustes learns one shared reference from training only.
    means = [z.mean(0) for z in x]
    centered = [z - c for z, c in zip(x, means)]
    canonical = centered[0].copy()
    rotations = [np.eye(768) for _ in range(3)]
    for _ in range(5):
        for i in range(3):
            u, _, vt = np.linalg.svd(centered[i].T @ canonical, full_matrices=False)
            rotations[i] = u @ vt
        canonical = sum(z @ r for z, r in zip(centered, rotations)) / 3
    for a, b in PAIRS:
        m = rotations[a] @ rotations[b].T
        o = means[b] - means[a] @ m
        keep(
            f"canonical-{a}-{b}",
            normalize(q[a] @ m + o) @ normalize(p[b]).T,
            1,
            {
                "kind": "joint-canonical",
                "source": a,
                "target": b,
                "built_in_cycle_consistency": True,
            },
        )
    # Geometry-selected representation is a genuinely separate control.
    for a, b in PAIRS:
        va, vb = lock["geometry_selected_views"][a], lock["geometry_selected_views"][b]
        xa = np.asarray(arrays[a][va, train[indices], :], dtype=float)
        xb = np.asarray(arrays[b][vb, train[indices], :], dtype=float)
        m, o, _ = fit_moments(PairedMoments.from_arrays(xa, xb), diagnostics=False)
        keep(
            f"geometry-selection-{a}-{b}",
            normalize(np.asarray(arrays[a][va, all_ids, :]) @ m + o)
            @ normalize(arrays[b][vb, len(rows) :, :]).T,
            1,
            {
                "kind": "geometry-selected",
                "source": a,
                "target": b,
                "source_view": va,
                "target_view": vb,
            },
        )
    # The retrieval encoder's intended sentence output is kept separate from token pooling.
    keep(
        "mpnet-sentence-native",
        normalize(arrays[2][10, all_ids, :])
        @ normalize(arrays[2][10, len(rows) :, :]).T,
        1,
        {"kind": "sentence-output", "model": 2},
    )
    save(root / "method-lock.json", methods)
    # Calibrated reports for primary/native controls; dimension curves retain raw
    # functional metrics at every grid point. This avoids conflating rank with confidence.
    report = {
        "baseline": "17e4fae62e6a3a13ea9df4d2bf076e0250c7f9ce",
        "selection_id": lock["selection_id"],
        "primary_n": primary_n,
        "primary_dimension": 768,
        "curves": curves,
        "attempts": run_attempts,
        "controls": controls,
        "paths": paths,
        "cycles": cycles,
        "transform_ids": transforms,
        "methods": {},
        "model_metadata": meta,
        "final_label_hash": digest([r["target"] for r in final_rows]),
        "single_source_execution": "source vectors plus fixed target prototypes only; target query vectors are separate oracle data",
    }
    report["seconds_before_calibration"] = time.monotonic() - started
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(root / "report-base.json", report)
    summarize(root)


def summarize(root):
    root = Path(root)
    rows, inventory = load_rows(root)
    query_rows = [r for r in rows if r["split"] != "train"]
    partition = {
        s: np.array([i for i, r in enumerate(query_rows) if r["split"] == s])
        for s in ("development", "calibration", "evaluation")
    }
    h = partition["evaluation"]
    final_rows = [query_rows[i] for i in h]
    cal_rows = [query_rows[i] for i in partition["calibration"]]
    report = json.loads((root / "report-base.json").read_text())
    methods = json.loads((root / "method-lock.json").read_text())
    lock = json.loads((root / "selection-lock.json").read_text())
    scores_dir = root / "scores"
    started = time.monotonic()
    retained = {}
    for name, details in methods.items():
        if "-d" in name and not any(
            "-d" + str(d) + "-" in name or name.endswith("-d" + str(d))
            for d in (16, 768)
        ):
            continue
        scores = np.load(scores_dir / (name + ".npy"), mmap_mode="r")
        entry = {**details, "policies": {}}
        for gated in (False, True):
            policy = "gated" if gated else "ungated"
            identity = digest(
                [
                    lock["selection_id"],
                    name,
                    details,
                    policy,
                    report["transform_ids"],
                    lock["model_cache_keys"],
                    digest(inventory),
                ]
            )
            calibrator = fit_temperature(
                scores[partition["calibration"]], cal_rows, inventory, gated, identity
            )
            pp = probabilities(scores[h], final_rows, inventory, calibrator, identity)
            ranking = retrieval_rows(scores[h], final_rows, inventory, gated)
            entry["policies"][policy] = {
                "retrieval": rank_summary(scores[h], final_rows, inventory, gated),
                "calibration": calibrator,
                "probability": probability_summary(pp, final_rows, inventory),
                "tracks": {
                    track: rank_summary(
                        scores[h][ids], [final_rows[i] for i in ids], inventory, gated
                    )
                    for track in (
                        "heldout_domain",
                        "heldout_expression",
                        "heldout_concept",
                    )
                    if len(
                        ids := np.array(
                            [
                                i
                                for i, r in enumerate(final_rows)
                                if track in r["tracks"]
                            ]
                        )
                    )
                },
            }
            if not gated:
                retained[name] = ranking["mrr"]
        report["methods"][name] = entry
        save(root / "report-progress.json", report)
        print("Calibrated", name, flush=True)
    comparisons = {}
    for name, values in retained.items():
        details = methods[name]
        references = ["native-fusion"]
        if "source" in details:
            references += [f"native-{details['source']}", f"native-{details['target']}"]
        if name.startswith("transfer-d768-"):
            a, b = details["source"], details["target"]
            references += [
                f"transfer-d16-{a}-{b}",
                f"random-s0-{a}-{b}",
                f"shuffled-s0-{a}-{b}",
                f"ridge-{a}-{b}",
            ]
        comparisons[name] = {
            ref: {
                group: paired_interval(
                    values, retained[ref], [r[group] for r in final_rows]
                )
                for group in ("document", "expression")
            }
            for ref in dict.fromkeys(references)
            if ref != name
        }
    report["paired_comparisons"] = comparisons
    report["seconds"] = (
        report["seconds_before_calibration"] + time.monotonic() - started
    )
    report["peak_rss_kib"] = max(
        report["peak_rss_kib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    report["artifact_bytes"] = sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file()
    )
    save(root / "report.json", report)
    print("Evaluation complete", report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate", "summarize"))
    parser.add_argument("--root", default=".semantic/cycle-3")
    args = parser.parse_args()
    {"select": select, "evaluate": evaluate, "summarize": summarize}[args.stage](
        args.root
    )
