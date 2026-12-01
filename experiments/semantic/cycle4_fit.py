"""Training-only full-width, dimension, residual and displacement fitting.

No final labels or final summary statistics are used by this module. Map files
are local artifacts; the small manifest is suitable for the public report.
"""

import argparse
import hashlib
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import context_difference
from perception.transfer import PairedMoments, fit_moments

from .cycle3_corpus import nested_order
from .cycle4 import PAIRS, SIZES, training_prototypes, vectors
from .cycle4_corpus import load, save


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.rows, self.inventory = load(root)
        self.train = np.array(
            [i for i, r in enumerate(self.rows) if r["split"] == "train"]
        )
        self.queries = np.array(
            [i for i, r in enumerate(self.rows) if r["split"] != "train"]
        )
        self.meta = {
            m: json.loads((self.root / f"full-{m}.json").read_text())
            for m in range(4)
            if (self.root / f"full-{m}.json").exists()
        }
        if not {0, 1, 2} <= self.meta.keys():
            raise ValueError("All three primary caches must be complete")
        self.arrays = {
            m: np.load(meta["array"], mmap_mode="r") for m, meta in self.meta.items()
        }
        self.extraction_items_hash = None
        if any("cache_key" in meta for meta in self.meta.values()):
            items = self.rows + [
                p | {"context_id": "inventory:" + p["id"]} for p in self.inventory
            ]
            self.extraction_items_hash = digest(items)
            repair_path = self.root / "corpus-id-repair.json"
            if repair_path.exists():
                repair = json.loads(repair_path.read_text())
                if (
                    self.extraction_items_hash
                    != repair["corrected_extraction_items_hash"]
                ):
                    raise ValueError(
                        "Corrected corpus does not match the explicit cache binding"
                    )
                self.extraction_items_hash = repair["original_extraction_items_hash"]
            for meta in self.meta.values():
                self.validate_cache_binding(meta)
        self.lock = json.loads((self.root / "selection-lock.json").read_text())
        for m, meta in self.meta.items():
            selection = (
                json.loads((self.root / "highwidth-selection-lock.json").read_text())
                if m == 3
                else self.lock
            )
            if list(meta["views"][0]) != list(selection["selected_views"][str(m)]):
                raise ValueError("Full cache disagrees with selection lock")
        self.registry_path = self.root / "fit-manifest.json"
        self.registry = (
            json.loads(self.registry_path.read_text())
            if self.registry_path.exists()
            else {}
        )
        (self.root / "maps").mkdir(exist_ok=True)
        self._references = {}
        self._orders = {}

    def value(self, model, ids, view=0):
        return vectors(self.meta[model], self.arrays[model], view, ids)

    def validate_cache_binding(self, meta):
        if "cache_key" in meta:
            expected = digest(
                [
                    self.extraction_items_hash,
                    meta["contracts"],
                    meta["ids"],
                    "full",
                    "float32-cache-v2",
                ]
            )
            if meta["cache_key"] != expected:
                raise ValueError(
                    "Representation cache belongs to different observation inputs"
                )

    def prototypes(self, model, view=0):
        return self.value(
            model, np.arange(len(self.rows), len(self.rows) + len(self.inventory)), view
        )

    def order(self, seed):
        if seed not in self._orders:
            self._orders[seed] = self.train[
                nested_order([self.rows[i] for i in self.train], seed)
            ]
        return self._orders[seed]

    def reference(self, model, kind):
        key = (model, kind)
        if key not in self._references:
            path = self.root / "references" / f"{kind}-{model}.npz"
            value = np.load(path, allow_pickle=False)
            self._references[key] = (
                dict(zip(value["expressions"].tolist(), value["vectors"])),
                value["fallback"],
            )
        return self._references[key]

    def subtract(self, model, values, rows, kind, normalization):
        refs, fallback = self.reference(model, kind)
        references = np.array([refs.get(r["expression"], fallback) for r in rows])
        return context_difference(values, references, normalization)[0]

    def save_map(self, name, linear, offset, info, **extra):
        if "training_hash" not in extra:
            base_n = (
                50000 if extra.get("representation") == "displacement" else extra["n"]
            )
            extra["training_hash"] = digest(
                [self.rows[i]["id"] for i in self.order(extra.get("seed", 0))[:base_n]]
            )
        path = self.root / "maps" / (name + ".npz")
        np.savez(path, linear=linear, offset=offset)
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        contract = dict(
            source=self.meta[extra["source"]]["contracts"][0],
            target=self.meta[extra["target"]]["contracts"][0]
            if extra.get("target") is not None
            else "class-scores",
            representation=extra.get("representation"),
            reference=extra.get("reference"),
            subtraction=extra.get("subtraction"),
        )
        self.registry[name] = dict(
            file=str(path),
            sha256=checksum,
            contracts=contract,
            diagnostics=info,
            **extra,
        )
        save(self.registry_path, self.registry)
        print("Fit", name, flush=True)


def paired(x, y):
    return PairedMoments.from_arrays(x, y)


def reverse(stats):
    return PairedMoments(
        stats.n, stats.mean_y, stats.mean_x, stats.yy, stats.xx, stats.xy.T
    )


def basis(covariance):
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(-values, kind="stable")
    vectors, values = vectors[:, order], np.maximum(values[order], 0)
    pivots = np.argmax(abs(vectors), axis=0)
    vectors *= np.where(vectors[pivots, np.arange(len(pivots))] < 0, -1.0, 1.0)
    return vectors, values


def primary(data):
    for seed in range(3):
        order = data.order(seed)
        for n in SIZES:
            ids = order[:n]
            if len(ids) != n:
                raise ValueError(
                    "Insufficient training observations for the declared primary grid cell"
                )
            provenance = dict(
                n=n,
                seed=seed,
                training_hash=digest([data.rows[i]["id"] for i in ids]),
                source_query_passes=1,
                target_query_passes=0,
                representation="absolute",
            )
            stats = {}
            x = {m: data.value(m, ids) for m in range(3)}
            for a, b in PAIRS:
                name = f"absolute-{a}-{b}-{n}-{seed}"
                if name in data.registry:
                    continue
                start = time.monotonic()
                s = reverse(stats[b, a]) if (b, a) in stats else paired(x[a], x[b])
                stats[a, b] = s
                linear, offset, info = fit_moments(s)
                info["fit_seconds"] = time.monotonic() - start
                data.save_map(
                    name,
                    linear,
                    offset,
                    info,
                    source=a,
                    target=b,
                    kind="primary",
                    **provenance,
                )
            if seed == 0 and n == 50000:
                for a, b in PAIRS:
                    s = stats.get((a, b))
                    if s is None:
                        s = paired(x[a], x[b])
                    variants = dict(
                        uncentered=dict(centered=False),
                        proper=dict(proper=True),
                        scaled=dict(scaling="least-squares"),
                        norm_scaled=dict(scaling="norm"),
                        ridge=dict(ridge=0.01 * np.trace(s.xx) / x[a].shape[1]),
                    )
                    for kind, options in variants.items():
                        name = f"{kind}-{a}-{b}"
                        if name not in data.registry:
                            start = time.monotonic()
                            linear, offset, info = fit_moments(s, **options)
                            info["fit_seconds"] = time.monotonic() - start
                            data.save_map(
                                name,
                                linear,
                                offset,
                                info,
                                source=a,
                                target=b,
                                kind=kind,
                                **provenance,
                            )
                    for kind in ("identity", "random", "shuffled"):
                        name = f"{kind}-{a}-{b}"
                        if name in data.registry:
                            continue
                        rng = np.random.default_rng(0)
                        if kind == "shuffled":
                            linear, offset, info = fit_moments(
                                paired(x[a], x[b][rng.permutation(n)])
                            )
                        else:
                            linear = (
                                np.eye(x[a].shape[1])
                                if kind == "identity"
                                else np.linalg.qr(rng.normal(size=s.xy.shape))[0]
                            )
                            offset, info = (
                                np.zeros(x[b].shape[1]),
                                dict(training_samples=n),
                            )
                        data.save_map(
                            name,
                            linear,
                            offset,
                            info,
                            source=a,
                            target=b,
                            kind=kind,
                            **provenance,
                        )


def dimensions(data):
    for seed in range(3):
        ids = data.order(seed)[:50000]
        x = {m: data.value(m, ids) for m in (0, 1)}
        means, pc, eigen = {}, {}, {}
        for m in (0, 1):
            stats = paired(x[m], x[m])
            means[m] = stats.mean_x
            pc[m], eigen[m] = basis(stats.xx)
        for dimension in (16, 64, 128, 256, 512, 768, 1024):
            for kind in ("pca", "random_projection"):
                projection = {}
                for m in (0, 1):
                    projection[m] = (
                        pc[m][:, :dimension]
                        if kind == "pca"
                        else np.linalg.qr(
                            np.random.default_rng(seed * 100 + m).normal(
                                size=(1024, 1024)
                            )
                        )[0][:, :dimension]
                    )
                z = {m: (x[m] - means[m]) @ projection[m] for m in (0, 1)}
                for a, b in ((0, 1), (1, 0)):
                    name = f"{kind}-{a}-{b}-{dimension}-{seed}"
                    if name in data.registry:
                        continue
                    start = time.monotonic()
                    linear, offset, info = fit_moments(paired(z[a], z[b]))
                    # Lift into the unchanged target-native inventory.
                    lifted = projection[a] @ linear @ projection[b].T
                    translation = (
                        means[b] - means[a] @ lifted + offset @ projection[b].T
                    )
                    info.update(
                        fit_seconds=time.monotonic() - start,
                        training_energy_source=float(
                            np.einsum("ij,ij->", z[a], z[a]) / eigen[a].sum()
                        ),
                        training_energy_target=float(
                            np.einsum("ij,ij->", z[b], z[b]) / eigen[b].sum()
                        ),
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
                        seed=seed,
                        n=50000,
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


def centroid_references(data):
    path = data.root / "references"
    path.mkdir(exist_ok=True)
    ids = data.order(0)[:50000]
    for m in data.meta:
        present = set(data.meta[m]["ids"]) if m == 3 else set(ids)
        model_ids = np.array([i for i in ids if i in present])
        rows = [data.rows[i] for i in model_ids]
        x = data.value(m, model_ids)
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["expression"]].append(i)
        expressions = sorted(groups)
        centers = np.array([x[groups[e]].mean(0) for e in expressions])
        np.savez(
            path / f"centroid-{m}.npz",
            expressions=np.asarray(expressions),
            vectors=centers,
            fallback=x.mean(0),
        )
        p, count = training_prototypes(x, rows, data.prototypes(m), data.inventory)
        np.save(path / f"training-prototypes-{m}.npy", p)
        save(
            path / f"centroid-{m}.json",
            dict(
                training_hash=digest([r["id"] for r in rows]),
                training_n=len(rows),
                expressions=len(groups),
                fallback="global training mean for unseen expression",
                training_senses=count,
            ),
        )


def residuals(data, kinds=("centroid",)):
    ids = data.order(0)[:50000]
    rows = [data.rows[i] for i in ids]
    for reference, normalization in itertools.product(
        kinds, ("none", "before-subtraction", "after-subtraction")
    ):
        x = {
            m: data.subtract(m, data.value(m, ids), rows, reference, normalization)
            for m in range(3)
        }
        for a, b in PAIRS:
            name = f"residual-{reference}-{normalization}-{a}-{b}"
            if name in data.registry:
                continue
            start = time.monotonic()
            # Residuals are differences: do not introduce a fitted offset.
            linear, offset, info = fit_moments(paired(x[a], x[b]), centered=False)
            info.update(
                fit_seconds=time.monotonic() - start,
                source_zero_fraction=float(
                    (np.linalg.norm(x[a], axis=1) <= 1e-8).mean()
                ),
                target_zero_fraction=float(
                    (np.linalg.norm(x[b], axis=1) <= 1e-8).mean()
                ),
            )
            data.save_map(
                name,
                linear,
                offset,
                info,
                source=a,
                target=b,
                kind="residual",
                reference=reference,
                subtraction=normalization,
                n=50000,
                seed=0,
                representation="residual",
                source_query_passes=1,
                target_query_passes=0,
            )


def displacement(data):
    ids = data.order(0)[:50000]
    groups = defaultdict(list)
    for i in ids:
        groups[data.rows[i]["expression"]].append(i)
    transitions = []
    for expression in sorted(groups):
        ordered = sorted(groups[expression], key=lambda i: data.rows[i]["id"])
        transitions.extend((int(a), int(b)) for a, b in zip(ordered[:-1], ordered[1:]))
    before, after = np.array(transitions).T
    x = {m: data.value(m, after) - data.value(m, before) for m in range(3)}
    for a, b in PAIRS:
        for kind in ("displacement", "shuffled_delta"):
            name = f"{kind}-{a}-{b}"
            if name in data.registry:
                continue
            target = (
                x[b]
                if kind == "displacement"
                else x[b][np.random.default_rng(0).permutation(len(before))]
            )
            linear, offset, info = fit_moments(paired(x[a], target), centered=False)
            data.save_map(
                name,
                linear,
                offset,
                info,
                source=a,
                target=b,
                kind=kind,
                representation="displacement",
                n=len(before),
                seed=0,
                transition_hash=digest(transitions),
                transition_observation_hash=digest(
                    [[data.rows[a]["id"], data.rows[b]["id"]] for a, b in transitions]
                ),
                transition_semantics="same-lexeme independent contexts, not progressive evidence",
                source_query_passes=1,
                target_query_passes=0,
            )


def supervised(data):
    ids = data.order(0)[:50000]
    lookup = {p["id"]: i for i, p in enumerate(data.inventory)}
    rows = [data.rows[i] for i in ids]
    counts = np.zeros(len(lookup))
    for row in rows:
        if row["target"] in lookup:
            counts[lookup[row["target"]]] += 1
    np.save(data.root / "references" / "lexical-counts.npy", counts)
    for m in range(3):
        name = f"supervised-{m}"
        if name in data.registry:
            continue
        x = np.asarray(data.value(m, ids), float)
        mean = x.mean(0)
        x -= mean
        target_mean = counts / len(x)
        xy = np.zeros((x.shape[1], len(lookup)))
        for vector, row in zip(x, rows):
            if row["target"] in lookup:
                xy[:, lookup[row["target"]]] += vector
        covariance = x.T @ x
        penalty = 0.01 * np.trace(covariance) / x.shape[1]
        linear = np.linalg.solve(covariance + penalty * np.eye(x.shape[1]), xy)
        offset = target_mean - mean @ linear
        data.save_map(
            name,
            linear,
            offset,
            dict(ridge=penalty),
            source=m,
            target=None,
            kind="supervised",
            representation="class-scores",
            n=len(x),
            seed=0,
            source_query_passes=1,
            target_query_passes=0,
        )


def context_shuffle(data):
    ids = data.order(0)[:50000]
    rows = [data.rows[i] for i in ids]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["expression"]].append(i)
    permutation = np.arange(len(ids))
    rng = np.random.default_rng(0)
    for expression in sorted(groups):
        group = groups[expression]
        permutation[group] = rng.permutation(group)
    for family in ("absolute", "residual"):
        x = {m: data.value(m, ids) for m in range(3)}
        if family == "residual":
            x = {m: data.subtract(m, x[m], rows, "centroid", "none") for m in range(3)}
        for a, b in PAIRS:
            name = f"context-shuffled-{family}-{a}-{b}"
            if name in data.registry:
                continue
            linear, offset, info = fit_moments(
                paired(x[a], x[b][permutation]), centered=family == "absolute"
            )
            info["shuffled_observation_fraction"] = float(
                np.mean(permutation != np.arange(len(ids)))
            )
            data.save_map(
                name,
                linear,
                offset,
                info,
                source=a,
                target=b,
                kind="context_shuffled",
                representation=family,
                reference="centroid" if family == "residual" else None,
                subtraction="none",
                n=len(ids),
                seed=0,
                target_training_hash=digest([rows[i]["id"] for i in permutation]),
                shuffle_policy="Within the same expression; preserves lexical pairing and changes contextual pairing",
                source_query_passes=1,
                target_query_passes=0,
            )


def canonical(data):
    ids = data.order(0)[:50000]
    rows = [data.rows[i] for i in ids]
    absolute = {m: np.asarray(data.value(m, ids), float) for m in range(3)}
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["expression"]].append(i)
    transitions = []
    for group in groups.values():
        ordered = sorted(group, key=lambda i: rows[i]["id"])
        transitions.extend(zip(ordered[:-1], ordered[1:]))
    before, after = np.array(transitions).T
    for family in ("absolute", "residual", "displacement"):
        if all(f"canonical-{family}-{a}-{b}" in data.registry for a, b in PAIRS):
            continue
        if family == "absolute":
            means = {m: absolute[m].mean(0) for m in range(3)}
            x = {m: absolute[m] - means[m] for m in range(3)}
        elif family == "residual":
            means = {m: np.zeros(1024) for m in range(3)}
            x = {
                m: data.subtract(m, absolute[m], rows, "centroid", "none")
                for m in range(3)
            }
        else:
            means = {m: np.zeros(1024) for m in range(3)}
            x = {m: absolute[m][after] - absolute[m][before] for m in range(3)}
        covariance = {(a, b): x[a].T @ x[b] for a in range(3) for b in range(a, 3)}
        covariance.update(
            {(a, b): covariance[b, a].T for a in range(3) for b in range(a)}
        )
        rotations = {0: np.eye(1024)}
        for m in (1, 2):
            u, _, vt = np.linalg.svd(covariance[m, 0], full_matrices=False)
            rotations[m] = u @ vt
        history = []
        for iteration in range(10):
            updated = {}
            for m in range(3):
                cross = sum(covariance[m, j] @ rotations[j] for j in range(3)) / 3
                u, _, vt = np.linalg.svd(cross, full_matrices=False)
                updated[m] = u @ vt
            gauge = updated[0].T
            rotations = {m: updated[m] @ gauge for m in range(3)}
            objective = float(
                sum(
                    np.sum(rotations[a] * (covariance[a, b] @ rotations[b]))
                    for a in range(3)
                    for b in range(3)
                )
            )
            history.append(objective)
            if len(history) > 1 and abs(history[-1] - history[-2]) <= 1e-6 * max(
                abs(history[-2]), 1
            ):
                break
        for a, b in PAIRS:
            linear = rotations[a] @ rotations[b].T
            offset = means[b] - means[a] @ linear
            data.save_map(
                f"canonical-{family}-{a}-{b}",
                linear,
                offset,
                dict(
                    iterations=len(history),
                    training_objective=history,
                    orthogonality_error=float(
                        np.linalg.norm(linear.T @ linear - np.eye(1024))
                    ),
                    cycle_consistent_by_construction=True,
                ),
                source=a,
                target=b,
                kind="canonical_joint",
                representation=family,
                n=len(x[a]),
                seed=0,
                source_query_passes=1,
                target_query_passes=0,
                reference="centroid" if family != "absolute" else None,
                subtraction="none",
                training_hash=digest([row["id"] for row in rows]),
                transition_observation_hash=digest(
                    [[rows[a]["id"], rows[b]["id"]] for a, b in transitions]
                )
                if family == "displacement"
                else None,
            )


def run(root, stage):
    data = Data(root)
    if stage in ("primary", "all"):
        primary(data)
    if stage in ("dimensions", "all"):
        dimensions(data)
    if stage in ("residuals", "all"):
        centroid_references(data)
        kinds = ["centroid"] + [
            k
            for k in ("isolated", "neutral")
            if all(
                (data.root / "references" / f"{k}-{m}.npz").exists() for m in range(3)
            )
        ]
        residuals(data, kinds)
        displacement(data)
        context_shuffle(data)
        supervised(data)
    if stage in ("canonical", "all"):
        canonical(data)
    save(
        data.root / f"stage-{stage}-complete.json",
        dict(
            stage=stage,
            registered_maps=len(data.registry),
            manifest_hash=digest(data.registry),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["primary", "dimensions", "residuals", "canonical", "all"]
    )
    parser.add_argument("--root", default=".semantic/cycle-4")
    args = parser.parse_args()
    run(args.root, args.stage)
