"""Matched-label ridge, genuine rank-512 rectangular controls, and held-out probes."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as PairedData
from .cycle6_corpus import sha
from .cycle6_extract import MODES
from .cycle6_extract import Data as SenseData
from .cycle7_alignment import spectrum
from .cycle7_learned import supervision, train
from .cycle7_metrics import paired


def maps(root):
    root = Path(root)
    supervised, label_hash, label_count = supervision()
    data = PairedData(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    path = root / "control-map-registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    for source, target in itertools.permutations(range(3), 2):
        for seed in range(3):
            ids = data.order(seed)[:5000].tolist()
            x, y = (np.asarray(caches[m].get(ids), float) for m in (source, target))
            for kind in (
                "supervised-ridge",
                "supervised-ridge-lambda0.0001",
                "supervised-ridge-lambda0.01",
                "dense-lr0.0003",
                "dense-lr0.003",
                "rectangular-pca512",
            ):
                name = f"{source}-{target}-{seed}-{kind}"
                if name in registry:
                    continue
                started = time.monotonic()
                if kind != "rectangular-pca512":
                    triples = (
                        supervised[source][0],
                        supervised[target][1],
                        supervised[target][2],
                    )
                    base = (
                        "supervised-ridge"
                        if kind.startswith("supervised-ridge")
                        else "dense"
                    )
                    rate = float(kind.split("-lr")[1]) if "-lr" in kind else None
                    penalty = (
                        float(kind.split("-lambda")[1]) if "-lambda" in kind else 1e-3
                    )
                    a, b, info = train(
                        x,
                        y,
                        triples,
                        base,
                        seed,
                        learning_rate=rate,
                        ridge_lambda=penalty,
                    )
                    info["objective"] = (
                        "Three-setting tuning budget: ridge penalties 1e-4/1e-3/1e-2, dense learning rates 3e-4/1e-3/3e-3; same labels/negatives and 100 updates. Ridge uses convex squared linear margin plus L2, dense uses normalized logistic ranking."
                    )
                else:
                    basis = spectrum(root, source, 5000, seed).basis[:, :512]
                    mx, my = x.mean(0), y.mean(0)
                    cross = ((x - mx) @ basis).T @ (y - my)
                    u, singular, vt = np.linalg.svd(cross, full_matrices=False)
                    rectangular = u @ vt
                    a = basis @ rectangular
                    b = my - mx @ a
                    info = dict(
                        source_rank=512,
                        target_width=1024,
                        map_rank=512,
                        roundtrip_rank_loss=512,
                        invertible=False,
                        native_model_width=1024,
                        independent_highwidth_claim=False,
                        semiorthogonal_error=float(
                            np.linalg.norm(rectangular @ rectangular.T - np.eye(512))
                        ),
                        singular_values=singular.tolist(),
                        parameter_count=int(rectangular.size),
                        objective="PCA source compression followed by rectangular Procrustes; not an invertible rotation",
                    )
                output = root / "control-maps" / (name + ".npz")
                output.parent.mkdir(exist_ok=True)
                np.savez(output, linear=a, offset=b)
                registry[name] = dict(
                    path=str(output),
                    sha256=sha(output),
                    status="COMPLETED",
                    diagnostics=info,
                    seconds=time.monotonic() - started,
                    identity=dict(
                        source=source,
                        target=target,
                        n=5000,
                        seed=seed,
                        kind=kind,
                        objective=(
                            "supervised"
                            if kind != "rectangular-pca512"
                            else "reconstruction"
                        ),
                        label_hash=label_hash if kind != "rectangular-pca512" else None,
                        label_count=label_count if kind != "rectangular-pca512" else 0,
                        training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
                        source_space=caches[source].identity["space_id"],
                        target_space=caches[target].identity["space_id"],
                    ),
                )
                save(path, registry)
                print(name, registry[name]["seconds"], flush=True)


def native_controls(root):
    import torch

    torch.set_num_threads(1)
    root = Path(root)
    supervised, label_hash, label_count = supervision()
    path = root / "readout-registry.json"
    registry = json.loads(path.read_text())
    for model, seed, rate in itertools.product(range(3), range(3), (0.0003, 0.003)):
        kind = f"native-classifier-lr{rate}"
        name = f"{model}-{seed}-{kind}"
        if name in registry:
            continue
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        q, p, n = supervised[model]
        qt, pt, nt = (torch.as_tensor(v, dtype=torch.float64) for v in (q, p, n))
        parameter = torch.nn.Parameter(torch.eye(q.shape[1], dtype=torch.float64))
        optimizer = torch.optim.Adam([parameter], lr=rate)
        losses = []
        started = time.monotonic()
        for step in range(100):
            ix = rng.choice(len(q), size=min(256, len(q)), replace=False)
            qa = torch.nn.functional.normalize(qt[ix] @ parameter, dim=1)
            pa = torch.nn.functional.normalize(pt[ix], dim=1)
            na = torch.nn.functional.normalize(nt[ix], dim=1)
            full = torch.sum(
                torch.nn.functional.normalize(qt[ix], dim=1) * (pa - na), dim=1
            )
            margin = torch.sum(qa * (pa - na), dim=1)
            loss = torch.nn.functional.softplus(-margin / 0.1).mean() + torch.mean(
                (margin - full) ** 2
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([parameter], 1)
            optimizer.step()
            losses.append(float(loss.detach()))
        matrix = parameter.detach().numpy()
        destination = root / "readouts" / (name + ".npz")
        np.savez(destination, linear=matrix, offset=np.zeros(matrix.shape[0]))
        registry[name] = dict(
            status="COMPLETED",
            path=str(destination),
            sha256=sha(destination),
            identity=dict(
                model=model,
                seed=seed,
                kind=kind,
                label_hash=label_hash,
                label_count=label_count,
                trained_widths=[1024],
                evaluated_widths=[1024],
                learning_rate=rate,
            ),
            seconds=time.monotonic() - started,
            losses=losses,
            parameter_count=matrix.size,
            orthogonality_error=float(np.linalg.norm(matrix.T @ matrix - np.eye(1024))),
            adaptation="Frozen native classifier, matched training labels/negatives, 100 updates; three learning-rate settings including the original 0.001 control",
        )
        save(path, registry)
        print(name, registry[name]["seconds"], flush=True)


def ridge_classify(x, y, labels, classes):
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    a = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    b = np.column_stack([np.ones(len(y)), (y - mean) / scale])
    targets = np.eye(classes)[labels]
    penalty = np.eye(a.shape[1])
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(a.T @ a + penalty, a.T @ targets)
    return (b @ weights).argmax(1)


def probes(root):
    root = Path(root)
    data = SenseData(".semantic/cycle-6")
    train_ids = [i for i, r in enumerate(data.rows) if r["split"] == "train"]
    dev_ids = [i for i, r in enumerate(data.rows) if r["split"] == "development"]
    # Covariance basis is fitted ONLY to this probe's training population,
    # preventing any overlap in the larger paired-corpus covariance population.
    report = dict(
        scope="Exploratory held-out Cycle 6 development probes, no Cycle 6 final labels; matched training labels and fixed ridge penalty; no causal importance claim",
        models={},
    )
    train_rows = [data.rows[i] for i in train_ids]
    dev_rows = [data.rows[i] for i in dev_ids]
    position = lambda r: r["start"] / max(1, len(r["text"]))
    cuts = np.quantile([position(r) for r in train_rows], [0.25, 0.5, 0.75])
    tasks = {}
    for task in ("lexical", "sense", "position"):

        def label(r):
            if task == "lexical":
                return r["expression"]
            if task == "sense":
                return sorted(r.get("senses", []))[0] if r.get("senses") else None
            return int(np.searchsorted(cuts, position(r)))

        from collections import Counter

        counts = Counter(label(r) for r in train_rows)
        classes = sorted(
            (k for k, v in counts.items() if k is not None and v >= 3), key=str
        )
        lookup = {v: i for i, v in enumerate(classes)}
        ti = [i for i, r in enumerate(train_rows) if label(r) in lookup]
        di = [i for i, r in enumerate(dev_rows) if label(r) in lookup]
        tasks[task] = (
            ti,
            di,
            np.array([lookup[label(train_rows[i])] for i in ti]),
            np.array([lookup[label(dev_rows[i])] for i in di]),
            len(classes),
        )
    for model in range(3):
        cache = Cache(data, model, MODES[model])
        x, y = (np.asarray(cache.get(ids), float) for ids in (train_ids, dev_ids))
        mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        rng = np.random.default_rng(7)
        bases = dict(
            top128=vt[:128].T,
            tail128=vt[-128:].T,
            random128=np.linalg.qr(rng.normal(size=(1024, 128)))[0],
            full=np.eye(1024),
        )
        result = {}
        for task, (ti, di, a, b, n) in tasks.items():
            if len(di) < 20 or n < 2:
                result[task] = dict(
                    status="COVERAGE_BLOCKED", train=len(ti), heldout=len(di), classes=n
                )
                continue
            majority = np.bincount(a).argmax()
            weights = np.array([1 / np.sum(b == v) for v in b])
            weights /= weights.sum()
            scores = {}
            for name, basis in bases.items():
                pred = ridge_classify(
                    (x[ti] - mean) @ basis, (y[di] - mean) @ basis, a, n
                )
                correct = (pred == b).astype(float)
                scores[name] = dict(
                    micro=float(correct.mean()),
                    macro=float(weights @ correct),
                    relative_to_majority=paired(
                        correct,
                        (b == majority).astype(float),
                        [dev_rows[i] for i in di],
                        family=3,
                    ),
                )
            nuisance = lambda rows: np.array(
                [
                    [
                        len(r["text"]),
                        len(r["surface"]),
                        r["start"] / max(1, len(r["text"])),
                    ]
                    for r in rows
                ],
                float,
            )
            pred = ridge_classify(
                nuisance([train_rows[i] for i in ti]),
                nuisance([dev_rows[i] for i in di]),
                a,
                n,
            )
            scores["length-and-position-only"] = dict(
                micro=float(np.mean(pred == b)), macro=float(weights @ (pred == b))
            )
            shuffled = ridge_classify(
                (x[ti] - mean) @ bases["top128"],
                (y[di] - mean) @ bases["top128"],
                rng.permutation(a),
                n,
            )
            scores["shuffled-top128"] = dict(
                micro=float(np.mean(shuffled == b)),
                macro=float(weights @ (shuffled == b)),
            )
            result[task] = dict(
                status="COMPLETED",
                train=len(ti),
                heldout=len(di),
                classes=n,
                training_labels_hash=digest(a.tolist()),
                majority_micro=float(np.mean(b == majority)),
                scores=scores,
            )
        report["models"][str(model)] = result
        save(root / "probe-results.json", report)
        print("probes", model, flush=True)
    save("docs/semantic-perception/cycle-7-probe-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["maps", "probes", "native"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(maps=maps, probes=probes, native=native_controls)[a.stage](a.root)
