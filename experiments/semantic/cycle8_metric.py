"""Matched fixed-map/metric, fixed-metric/map and joint-learning factorial."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.metric_learning import canonical_metric_factor, psd_factor
from perception.spectral import householder

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as PairedData
from .cycle6_corpus import sha
from .cycle7_alignment import matrices
from .cycle7_extract import MODES
from .cycle7_learned import supervision, transform
from .cycle8_data import read


def train(q, p, n, x, y, linear, offset, kind, seed, steps=60):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q, p, n, x, y = [torch.as_tensor(z, dtype=torch.float64) for z in (q, p, n, x, y)]
    width = q.shape[1]
    base = torch.as_tensor(linear, dtype=torch.float64)
    offset_t = torch.as_tensor(offset, dtype=torch.float64)
    metric_kind = (
        kind
        if kind in {"diagonal", "lowrank", "full"}
        else "lowrank" if kind == "joint" else "identity"
    )
    parameters = []
    if metric_kind == "full":
        parameters = [
            torch.nn.Parameter(torch.zeros(width, width, dtype=torch.float64))
        ]
    elif metric_kind != "identity":
        parameters = [torch.nn.Parameter(torch.zeros(width, dtype=torch.float64))]
        if metric_kind == "lowrank":
            parameters.append(
                torch.nn.Parameter(
                    torch.randn(width, min(32, width), dtype=torch.float64) * 0.001
                )
            )
    if kind in {"map", "joint"}:
        map_parameter = torch.nn.Parameter(base.clone())
    elif kind == "householder":
        map_parameter = torch.nn.Parameter(torch.randn(32, width, dtype=torch.float64))
    else:
        map_parameter = None
    optimize = parameters + ([] if map_parameter is None else [map_parameter])
    optimizer = torch.optim.Adam(optimize, lr=0.001)
    losses = []
    started = time.perf_counter()

    def mapped(z):
        if kind == "householder":
            return transform(z, map_parameter) + offset_t
        return z @ (base if map_parameter is None else map_parameter) + offset_t

    for step in range(steps):
        ids = rng.choice(len(q), min(64, len(q)), replace=False)
        paired = rng.choice(len(x), min(64, len(x)), replace=False)
        factor = psd_factor(parameters, metric_kind, width)
        z = torch.nn.functional.normalize(mapped(q[ids]) @ factor, dim=1)
        positive = torch.nn.functional.normalize(p[ids] @ factor, dim=1)
        negative = torch.nn.functional.normalize(n[ids] @ factor, dim=1)
        loss = torch.nn.functional.softplus(
            ((z * negative).sum(1) - (z * positive).sum(1)) / 0.1
        ).mean()
        if map_parameter is not None:
            loss = loss + 0.1 * torch.mean((mapped(x[paired]) - y[paired]) ** 2) / (
                torch.mean(y[paired] ** 2) + 1e-12
            )
            if kind != "householder":
                loss = loss + 0.001 * torch.mean((map_parameter - base) ** 2)
        if parameters:
            loss = loss + 0.001 * sum(torch.mean(v**2) for v in parameters)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite metric loss")
        losses.append(float(loss.detach()))
    with torch.no_grad():
        factor, diagnostic = canonical_metric_factor(
            psd_factor(parameters, metric_kind, width).numpy()
        )
    result_map = (
        linear
        if map_parameter is None
        else (
            householder(map_parameter.detach().numpy())
            if kind == "householder"
            else map_parameter.detach().numpy()
        )
    )
    return dict(linear=result_map, offset=offset, factor=factor), dict(
        kind=kind,
        metric_kind=metric_kind,
        seed=seed,
        steps=steps,
        batch_size=64,
        learning_rate=0.001,
        regularization=0.001,
        reconstruction_weight=0.1,
        parameters=sum(v.numel() for v in optimize),
        metric_parameters=sum(v.numel() for v in parameters),
        map_parameters=0 if map_parameter is None else map_parameter.numel(),
        losses=losses,
        seconds=time.perf_counter() - started,
        metric=diagnostic,
        orthogonality_error=(
            float(np.max(abs(result_map.T @ result_map - np.eye(width))))
            if kind == "householder"
            else None
        ),
        determinant_parity="even: +1" if kind == "householder" else None,
        metric_family_note="Full factor is I plus a Frobenius-bounded .45 perturbation; diagonal exp(2*tanh) and rank-32 addend have analytic positive/condition bounds",
    )


def run(root):
    root = Path(root)
    plan = read("plan", root)
    cells = [c for c in plan["cells"] if c["package"] == "WP03"]
    triples, label_hash, count = supervision()
    paired_data = PairedData(".semantic/cycle-5")
    caches = {m: Cache(paired_data, m, MODES[m]) for m in range(3)}
    prior = read("alignment-selection", ".semantic/cycle-7")
    development = read("map-development-metrics", ".semantic/cycle-7")
    directory = root / "metric-maps"
    directory.mkdir(exist_ok=True)
    path = root / "metric-registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    for cell in cells:
        identifier = cell["id"]
        if identifier in registry:
            assert sha(registry[identifier]["path"]) == registry[identifier]["sha256"]
            continue
        lease = json.loads(Path(os.environ["CYCLE8_RESOURCE_LEASE"]).read_text())
        if not lease["healthy"] or time.time() - lease["epoch"] > 5:
            raise TimeoutError("Numerical supervisor lease expired")
        a, b, seed, kind = (cell[k] for k in ("source", "target", "seed", "kind"))
        base_entry = None
        if a != b:
            selected = prior["directions"][f"{a}-{b}"]["baseline"]["cells"][seed]
            base_entry = prior["maps"][development[selected]["map"]]
            assert sha(base_entry["path"]) == base_entry["sha256"]
            linear, offset, _, _ = matrices(".semantic/cycle-7", base_entry)
            size = base_entry["identity"]["n"]
        else:
            linear, offset, size = np.eye(1024), np.zeros(1024), 10000
        ids = paired_data.order(seed)[:size]
        if len(ids) != size or any(
            not caches[m].completed.issuperset(map(int, ids)) for m in {a, b}
        ):
            registry[identifier] = dict(
                status="UNAVAILABLE",
                reason="Exact complete paired training population missing",
                identity=cell,
            )
            save(path, registry)
            continue
        x, y = (np.asarray(caches[m].get(ids), float) for m in (a, b))
        arrays, diagnostic = train(
            triples[a][0],
            triples[b][1],
            triples[b][2],
            x,
            y,
            linear,
            offset,
            kind,
            seed,
        )
        target = directory / (identifier + ".npz")
        np.savez(target, **arrays)
        registry[identifier] = dict(
            status="COMPLETED",
            path=str(target),
            sha256=sha(target),
            identity=cell,
            base_map=base_entry,
            diagnostic=diagnostic,
            label_hash=label_hash,
            supervised_triples=count,
            training_ids_hash=digest([paired_data.rows[int(i)]["id"] for i in ids]),
            paired_rows=size,
            source_space=caches[a].identity["space_id"],
            target_space=caches[b].identity["space_id"],
            fit_scope="Cycle 6 training labels and exact Cycle 5 training vectors only; no prior final labels",
        )
        save(path, registry)
        print(
            json.dumps(
                dict(
                    cell=identifier,
                    seconds=diagnostic["seconds"],
                    initial_loss=diagnostic["losses"][0],
                    final_loss=diagnostic["losses"][-1],
                )
            ),
            flush=True,
        )
    save("docs/semantic-perception/cycle-8-metric-registry.json", registry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-8")
    run(p.parse_args().root)
