"""Exact-width spectral maps with paired training identities and source-only queries."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.spectral import Spectrum
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as TrainingData
from .cycle6_corpus import sha
from .cycle6_extract import MODES


def spectrum(root, model, n, seed):
    p = Path(root) / "spectra" / f"spectra-{model}-{n}-{seed}.npz"
    data = np.load(p)
    return Spectrum(data["mean"], data["values"], data["basis"], int(data["count"]))


def matrices(root, entry):
    data = np.load(entry["path"])
    if "linear" in data:
        return data["linear"], data["offset"], None, None
    spec = entry["identity"]
    source = spectrum(root, spec["source"], spec["n"], spec["seed"])
    target = spectrum(root, spec["target"], spec["n"], spec["seed"])
    a = source.operator(spec["alpha_source"], spec["epsilon"])
    b = target.operator(spec["alpha_target"], spec["epsilon"])
    conditioned = a @ data["rotation"]
    native = np.linalg.solve(b.T, conditioned.T).T
    return native, target.mean - source.mean @ native, conditioned, b


def fit(root, phase):
    root = Path(root)
    data = TrainingData(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    path = root / "map-registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    selected = (
        json.loads((root / "conditioning-development.json").read_text())
        if phase in {"selected", "expansion"}
        else {}
    )
    cases = (
        [(5000, 0)]
        if phase == "grid"
        else list(
            itertools.product(
                (50000,) if phase == "expansion" else (5000, 10000), (0, 1, 2)
            )
        )
    )
    admitted = None
    if phase == "expansion":
        admitted = {
            tuple(map(int, k.split("-")))
            for k, v in json.loads((root / "expansion-admission.json").read_text())[
                "directions"
            ].items()
            if v["status"] == "ADMITTED"
        }
    for n, seed in cases:
        ids = data.order(seed)[:n].tolist()
        if len(ids) != n:
            raise ValueError("Exact training population unavailable")
        used = (
            set(range(3))
            if admitted is None
            else {m for pair in admitted for m in pair}
        )
        vectors = {m: np.asarray(caches[m].get(ids), float) for m in used}
        if phase == "expansion":
            for m, values in vectors.items():
                path_spec = root / "spectra" / f"spectra-{m}-{n}-{seed}.npz"
                if not path_spec.exists():
                    spec = Spectrum.fit(values)
                    np.savez(
                        path_spec,
                        mean=spec.mean,
                        values=spec.values,
                        basis=spec.basis,
                        count=n,
                    )
        for source, target in itertools.permutations(range(3), 2):
            if admitted is not None and (source, target) not in admitted:
                continue
            x, y = vectors[source], vectors[target]
            sx, sy = spectrum(root, source, n, seed), spectrum(root, target, n, seed)
            cross = (x - sx.mean).T @ (y - sy.mean)
            conditions = (
                [
                    (f"grid-{alpha}-{eps}", alpha, alpha, eps)
                    for alpha, eps in itertools.product(
                        (0, 0.25, 0.5, 0.75, 1), (1e-6, 1e-4, 1e-2)
                    )
                ]
                if phase == "grid"
                else []
            )
            if phase in {"selected", "expansion"}:
                chosen = selected[f"{source}-{target}"]
                a, e = chosen["alpha"], chosen["epsilon"]
                conditions = [
                    ("selected-symmetric", a, a, e),
                    ("selected-source", a, 0, e),
                    ("selected-target", 0, a, e),
                ]
            for kind, a, b, eps in conditions:
                name = f"{source}-{target}-{n}-{seed}-{kind}"
                if name in registry:
                    if sha(registry[name]["path"]) != registry[name]["sha256"]:
                        raise ValueError("Immutable map modified")
                    continue
                started = time.monotonic()
                ta, tb = sx.operator(a, eps), sy.operator(b, eps)
                u, _, vt = np.linalg.svd(ta @ cross @ tb, full_matrices=False)
                rotation = u @ vt
                output = root / "maps" / (name + ".npz")
                output.parent.mkdir(exist_ok=True)
                np.savez(output, rotation=rotation)
                identity = dict(
                    source=source,
                    target=target,
                    n=n,
                    seed=seed,
                    kind=kind,
                    alpha_source=a,
                    alpha_target=b,
                    epsilon=eps,
                    training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
                    source_space=caches[source].identity["space_id"],
                    target_space=caches[target].identity["space_id"],
                    precision="float64",
                )
                registry[name] = dict(
                    identity=identity,
                    path=str(output),
                    sha256=sha(output),
                    seconds=time.monotonic() - started,
                    orthogonality_error=float(
                        np.linalg.norm(
                            rotation.T @ rotation - np.eye(rotation.shape[0])
                        )
                    ),
                    status="COMPLETED",
                    target_query_encodings=0,
                )
                save(path, registry)
                print(name, registry[name]["seconds"], flush=True)
            kinds = ["orthogonal", "scaled", "ridge"]
            if n == 5000 and seed == 0:
                kinds += ["shuffled", "random", "identity"]
            for kind in kinds:
                name = f"{source}-{target}-{n}-{seed}-{kind}"
                if name in registry:
                    continue
                started = time.monotonic()
                rng = np.random.default_rng(seed)
                paired_y = y[rng.permutation(len(y))] if kind == "shuffled" else y
                moments = PairedMoments.from_arrays(x, paired_y)
                linear, offset, diagnostics = fit_moments(
                    moments, centered=True, ridge=1.0 if kind == "ridge" else None
                )
                if kind == "scaled":
                    scale = float(
                        np.linalg.norm(y - sy.mean)
                        / max(np.linalg.norm(x - sx.mean), 1e-300)
                    )
                    linear *= scale
                    offset = sy.mean - sx.mean @ linear
                    diagnostics["norm_scale"] = scale
                elif kind in ("random", "identity"):
                    linear = (
                        np.linalg.qr(rng.normal(size=linear.shape))[0]
                        if kind == "random"
                        else np.eye(linear.shape[0])
                    )
                    offset = sy.mean - sx.mean @ linear
                    diagnostics = {"control": kind, "centered_translation": True}
                output = root / "maps" / (name + ".npz")
                np.savez(output, linear=linear, offset=offset)
                registry[name] = dict(
                    identity=dict(
                        source=source,
                        target=target,
                        n=n,
                        seed=seed,
                        kind=kind,
                        training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
                        source_space=caches[source].identity["space_id"],
                        target_space=caches[target].identity["space_id"],
                        precision="float64",
                    ),
                    path=str(output),
                    sha256=sha(output),
                    seconds=time.monotonic() - started,
                    diagnostics=diagnostics,
                    status="COMPLETED",
                    target_query_encodings=0,
                )
                save(path, registry)
                print(name, registry[name]["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["grid", "selected", "expansion"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    fit(a.root, a.stage)
