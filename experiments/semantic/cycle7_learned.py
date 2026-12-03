"""Bounded task-aware maps and frozen nested readouts on cached training data."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.spectral import householder, ordered_psd_basis

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as PairedData
from .cycle6_corpus import sha
from .cycle6_extract import MODES
from .cycle6_extract import Data as SenseData


def supervision():
    data = SenseData(".semantic/cycle-6")
    triples = []
    for i, r in enumerate(data.rows):
        if r["split"] != "train":
            continue
        gold = sorted(set(r["senses"]) & set(r["candidates"]))
        negative = sorted(set(r["candidates"]) - set(r["senses"]))
        if gold and negative:
            # One deterministic same-expression hard-negative pair per training
            # observation; all methods receive these exact labels and budgets.
            triples.append(
                (
                    i,
                    len(data.rows) + data.lookup[gold[0]],
                    len(data.rows) + data.lookup[negative[0]],
                )
            )
    ids = np.asarray(triples, int)
    result = {}
    for m in range(3):
        cache = Cache(data, m, MODES[m])
        result[m] = tuple(np.asarray(cache.get(ids[:, j]), float) for j in range(3))
    return (
        result,
        digest([[data.items[i]["id"] for i in triple] for triple in triples]),
        len(triples),
    )


def transform(x, vectors):
    import torch

    for v in vectors:
        norm = torch.clamp(torch.sum(v * v), min=1e-20)
        x = x - 2 * (x @ v)[:, None] * v[None, :] / norm
    return x


def train(
    x,
    y,
    triples,
    kind,
    seed,
    count=32,
    steps=100,
    learning_rate=None,
    ridge_lambda=1e-3,
):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = x.shape[1]
    mx, my = x.mean(0), y.mean(0)
    xt = torch.as_tensor(x - mx, dtype=torch.float64)
    yt = torch.as_tensor(y - my, dtype=torch.float64)
    q, p, n = (
        (torch.as_tensor(z, dtype=torch.float64) for z in triples)
        if triples is not None
        else (None, None, None)
    )
    if kind == "householder":
        parameter = torch.nn.Parameter(torch.randn(count, width, dtype=torch.float64))
    else:
        u, _, vt = np.linalg.svd((x - mx).T @ (y - my), full_matrices=False)
        parameter = torch.nn.Parameter(torch.as_tensor(u @ vt, dtype=torch.float64))
    rate = (
        learning_rate
        if learning_rate is not None
        else (0.01 if kind == "householder" else 0.001)
    )
    optimizer = torch.optim.Adam([parameter], lr=rate)
    losses = []
    started = time.monotonic()
    for step in range(steps):
        ids = rng.choice(len(x), size=min(256, len(x)), replace=False)
        predict = (
            transform(xt[ids], parameter)
            if kind == "householder"
            else xt[ids] @ parameter
        )
        loss = torch.mean((predict - yt[ids]) ** 2) / (torch.mean(yt[ids] ** 2) + 1e-12)
        if triples is not None:
            ti = rng.choice(len(q), size=min(256, len(q)), replace=False)
            source = q[ti] - torch.as_tensor(mx)
            z = (
                transform(source, parameter)
                if kind == "householder"
                else source @ parameter
            ) + torch.as_tensor(my)
            if kind == "supervised-ridge":
                # Squared linear margin + reconstruction + L2 is a convex
                # ridge objective in W. The fixed target offset is included;
                # do not normalize the prediction (that would break linearity).
                difference = torch.nn.functional.normalize(
                    p[ti], dim=1
                ) - torch.nn.functional.normalize(n[ti], dim=1)
                margin = torch.sum(z * difference, dim=1)
                loss = (
                    loss
                    + torch.mean((margin - 1) ** 2)
                    + ridge_lambda * torch.mean(parameter**2)
                )
            else:
                z = torch.nn.functional.normalize(z, dim=1)
                positive = torch.sum(
                    z * torch.nn.functional.normalize(p[ti], dim=1), dim=1
                )
                negative = torch.sum(
                    z * torch.nn.functional.normalize(n[ti], dim=1), dim=1
                )
                loss = (
                    loss
                    + torch.nn.functional.softplus((negative - positive) / 0.1).mean()
                )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if kind == "full-orthogonal" and (step + 1) % 10 == 0:
            with torch.no_grad():
                u, _, vt = torch.linalg.svd(parameter, full_matrices=False)
                parameter.copy_(u @ vt)
        losses.append(float(loss.detach()))
    raw = parameter.detach().numpy()
    matrix = householder(raw) if kind == "householder" else raw
    if kind == "full-orthogonal":
        u, _, vt = np.linalg.svd(matrix, full_matrices=False)
        matrix = u @ vt
    return (
        matrix,
        my - mx @ matrix,
        dict(
            seconds=time.monotonic() - started,
            losses=losses,
            parameter_count=raw.size,
            updates=steps,
            learning_rate=rate,
            ridge_lambda=ridge_lambda if kind == "supervised-ridge" else None,
            converged=bool(
                abs(np.mean(losses[-10:]) - np.mean(losses[-20:-10])) < 1e-4
            ),
            orthogonality_error=float(
                np.linalg.norm(matrix.T @ matrix - np.eye(width))
            ),
            determinant_parity=(
                1
                if kind == "householder" and count % 2 == 0
                else -1 if kind == "householder" else None
            ),
            initialization=(
                "random reflection vectors"
                if kind == "householder"
                else "centered Procrustes"
            ),
            dtype="float64",
        ),
    )


def alignment(root):
    root = Path(root)
    supervised, label_hash, label_count = supervision()
    old = PairedData(".semantic/cycle-5")
    caches = {m: Cache(old, m, MODES[m]) for m in range(3)}
    path = root / "learned-map-registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    for source, target, seed in itertools.product(range(3), range(3), (0, 1, 2)):
        if source == target:
            continue
        ids = old.order(seed)[:5000].tolist()
        x, y = np.asarray(caches[source].get(ids), float), np.asarray(
            caches[target].get(ids), float
        )
        for objective in ("reconstruction", "supervised"):
            triples = (
                (supervised[source][0], supervised[target][1], supervised[target][2])
                if objective == "supervised"
                else None
            )
            for kind, count in [
                ("householder", 8),
                ("householder", 32),
                ("householder", 128),
                ("full-orthogonal", 1024),
                ("dense", 1024),
            ]:
                name = f"{source}-{target}-{seed}-{kind}-{count}-{objective}"
                if name in registry:
                    continue
                matrix, offset, info = train(x, y, triples, kind, seed, count)
                destination = root / "learned-maps" / (name + ".npz")
                destination.parent.mkdir(exist_ok=True)
                np.savez(destination, linear=matrix, offset=offset)
                registry[name] = dict(
                    path=str(destination),
                    sha256=sha(destination),
                    identity=dict(
                        source=source,
                        target=target,
                        seed=seed,
                        n=5000,
                        kind=kind,
                        reflections=count if kind == "householder" else None,
                        objective=objective,
                        training_ids_hash=digest([old.rows[i]["id"] for i in ids]),
                        label_hash=label_hash if triples is not None else None,
                        label_count=label_count if triples is not None else 0,
                        source_space=caches[source].identity["space_id"],
                        target_space=caches[target].identity["space_id"],
                    ),
                    diagnostics=info,
                    status="COMPLETED",
                )
                save(path, registry)
                print(name, info["seconds"], flush=True)


def readouts(root):
    import torch

    torch.set_num_threads(1)
    root = Path(root)
    supervised, label_hash, label_count = supervision()
    path = root / "readout-registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    for model, seed in itertools.product(range(3), (0, 1, 2)):
        q, p, n = supervised[model]
        from .cycle7_alignment import spectrum

        pca = spectrum(root, model, 5000, seed).basis
        width = q.shape[1]
        rng = np.random.default_rng(seed)
        for kind in (
            "pca",
            "random",
            "native-mrl",
            "adawidth-adaptation",
            "psd-adaptation",
            "linear",
            "native-classifier",
        ):
            name = f"{model}-{seed}-{kind}"
            if name in registry:
                continue
            if kind == "native-mrl" and model in (1, 2):
                registry[name] = dict(
                    status="UNAVAILABLE",
                    reason="No MRL claim for the selected BGE layer-12 or Mixedbread last-target-token view; sentence-level MRL documentation does not establish hidden-span prefix eligibility",
                    identity=dict(model=model, seed=seed, kind=kind),
                )
                save(path, registry)
                continue
            started = time.monotonic()
            losses = []
            parameter_count = 0
            torch.manual_seed(seed)
            if kind == "pca":
                matrix = pca
            elif kind == "random":
                matrix = np.linalg.qr(rng.normal(size=(width, width)))[0]
            elif kind == "native-mrl":
                matrix = np.eye(width)
            else:
                qt, pt, nt = (
                    torch.as_tensor(v, dtype=torch.float64) for v in (q, p, n)
                )
                if kind == "adawidth-adaptation":
                    parameter = torch.nn.Parameter(
                        torch.randn(32, width, dtype=torch.float64)
                    )
                elif kind == "psd-adaptation":
                    # Ordered learned PSD in a fixed 256D PCA subspace. This
                    # bounded operator cannot rotate outside that subspace.
                    initial = np.diag(np.linspace(2, 1, 256)) + rng.normal(
                        scale=0.001, size=(256, 256)
                    )
                    parameter = torch.nn.Parameter(
                        torch.as_tensor(initial, dtype=torch.float64)
                    )
                    fixed = torch.as_tensor(pca[:, :256], dtype=torch.float64)
                else:
                    parameter = torch.nn.Parameter(
                        torch.eye(width, dtype=torch.float64)
                    )
                parameter_count = parameter.numel()
                optimizer = torch.optim.Adam(
                    [parameter], lr=0.01 if kind == "adawidth-adaptation" else 0.001
                )
                for step in range(100):
                    ix = rng.choice(len(q), size=min(256, len(q)), replace=False)
                    batch = torch.cat([qt[ix], pt[ix], nt[ix]])
                    if kind == "adawidth-adaptation":
                        mapped = transform(batch, parameter)
                    elif kind == "psd-adaptation":
                        _, basis = torch.linalg.eigh(
                            parameter @ parameter.T
                            + torch.diag(torch.arange(256, dtype=torch.float64) * 1e-10)
                        )
                        mapped = batch @ fixed @ torch.flip(basis, dims=[1])
                    elif kind == "native-classifier":
                        mapped = torch.cat([qt[ix] @ parameter, pt[ix], nt[ix]])
                    else:
                        mapped = batch @ parameter
                    a, b, c = mapped.chunk(3)
                    full = torch.sum(
                        torch.nn.functional.normalize(qt[ix], dim=1)
                        * torch.nn.functional.normalize(pt[ix], dim=1),
                        dim=1,
                    ) - torch.sum(
                        torch.nn.functional.normalize(qt[ix], dim=1)
                        * torch.nn.functional.normalize(nt[ix], dim=1),
                        dim=1,
                    )
                    loss = 0
                    widths = (width,) if kind == "native-classifier" else (64, 128, 256)
                    for w in widths:
                        qa, pa, na = (
                            torch.nn.functional.normalize(v[:, :w], dim=1)
                            for v in (a, b, c)
                        )
                        margin = torch.sum(qa * (pa - na), dim=1)
                        loss = (
                            loss
                            + torch.nn.functional.softplus(-margin / 0.1).mean()
                            + torch.mean((margin - full) ** 2)
                        )
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([parameter], 1)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                raw = parameter.detach().numpy()
                if kind == "adawidth-adaptation":
                    matrix = householder(raw)
                elif kind == "psd-adaptation":
                    _, basis = ordered_psd_basis(raw)
                    matrix = np.column_stack([pca[:, :256] @ basis, pca[:, 256:]])
                else:
                    matrix = raw
            destination = root / "readouts" / (name + ".npz")
            destination.parent.mkdir(exist_ok=True)
            np.savez(destination, linear=matrix, offset=np.zeros(width))
            registry[name] = dict(
                status="COMPLETED",
                path=str(destination),
                sha256=sha(destination),
                identity=dict(
                    model=model,
                    seed=seed,
                    kind=kind,
                    label_hash=label_hash if losses else None,
                    label_count=label_count if losses else 0,
                    trained_widths=(
                        [width]
                        if kind == "native-classifier"
                        else [64, 128, 256] if losses else []
                    ),
                    evaluated_widths=[64, 128, 256, 512, 768, 1024],
                    psd_subspace_rank=256 if kind == "psd-adaptation" else None,
                ),
                seconds=time.monotonic() - started,
                losses=losses,
                parameter_count=parameter_count,
                orthogonality_error=float(
                    np.linalg.norm(matrix.T @ matrix - np.eye(width))
                ),
                adaptation="Frozen cached encoders; not backbone retraining",
                pca_statistics="Cycle 5 unlabeled training covariance; rotation without centering preserves full-width scores",
            )
            save(path, registry)
            print(name, registry[name]["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["alignment", "readouts"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(alignment=alignment, readouts=readouts)[a.stage](a.root)
