"""Training-only three-view score distillation; students encode one query view."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle6_corpus import sha
from .cycle6_extract import MODES, Data
from .cycle8_data import read


def lease():
    value = json.loads(Path(os.environ["CYCLE8_RESOURCE_LEASE"]).read_text())
    if not value["healthy"] or time.time() - value["epoch"] > 5:
        raise TimeoutError("Numerical supervisor lease expired")


def fuse(vectors, scales):
    return np.concatenate(
        [unit(v) / np.sqrt(3 * s) for v, s in zip(vectors, scales)], axis=1
    )


def prepare(root):
    started = time.perf_counter()
    data = Data(".semantic/cycle-6")
    ids = [i for i, r in enumerate(data.rows) if r["split"] == "train"]
    proto_ids = np.arange(len(data.rows), len(data.items))
    q, p = [], []
    for model in range(3):
        cache = Cache(data, model, MODES[model])
        q.append(unit(np.asarray(cache.get(ids), float)))
        p.append(unit(np.asarray(cache.get(proto_ids), float)))
    gold = [
        [data.lookup[s] for s in data.rows[i]["senses"] if s in data.lookup]
        for i in ids
    ]
    pairs = [
        (j, data.lookup[c])
        for j, i in enumerate(ids)
        for c in data.rows[i]["candidates"]
    ]
    means, scales = [], []
    for model in range(3):
        values = np.array([q[model][i] @ p[model][j] for i, j in pairs])
        means.append(float(values.mean()))
        scales.append(float(max(values.std(), 1e-8)))
    tq, tp = fuse(q, scales), fuse(p, scales)
    # Rank-equivalent weighted concatenation; exact score std and offset retained.
    scores = np.lib.format.open_memmap(
        root / "teacher-training-scores.npy",
        mode="w+",
        dtype="float64",
        shape=(len(ids), len(tp)),
    )
    for start in range(0, len(ids), 64):
        lease()
        scores[start : start + 64] = tq[start : start + 64] @ tp.T - np.mean(
            np.array(means) / scales
        )
    scores.flush()
    metadata = dict(
        training_ids=[data.rows[i]["id"] for i in ids],
        training_id_hash=digest([data.rows[i]["id"] for i in ids]),
        inventory_ids=[p["id"] for p in data.inventory],
        inventory_hash=digest([p["id"] for p in data.inventory]),
        label_hash=digest(gold),
        means=means,
        scales=scales,
        rows=len(ids),
        inventory=len(tp),
        seconds=time.perf_counter() - started,
        bytes=int(scores.nbytes + tq.nbytes + tp.nbytes),
        score_hash=sha(root / "teacher-training-scores.npy"),
        scope="Cycle 6 training queries only; final queries and labels never loaded for fitting",
        teacher_score="mean((native_cosine-mean)/scale); rankings equal fused dot products",
        teacher_encoders=3,
    )
    metadata_path = root / "teacher-training.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        assert {k: v for k, v in previous.items() if k != "seconds"} == {
            k: v for k, v in metadata.items() if k != "seconds"
        }
        metadata = previous
    else:
        save(metadata_path, metadata)
    return q, p, tq, tp, scores, gold, metadata


def analytic(q, teacher, kind):
    mx, my = q.mean(0), teacher.mean(0)
    x, y = q - mx, teacher - my
    if kind == "orthogonal":
        u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
        linear = u @ vt
    else:
        linear = np.linalg.solve(x.T @ x + 0.001 * np.eye(q.shape[1]), x.T @ y)
    return linear, my - mx @ linear


def optimize(q, p, tp, teacher_scores, gold, base, bias, kind, seed, steps=60):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    q, p, tp, w0, b = map(tensor, (q, p, tp, base, bias))
    native = kind == "native-supervised"
    shared = kind == "shared-fullkl"
    residual = kind.startswith("residual")
    if native:
        w = torch.nn.Parameter(torch.eye(q.shape[1], dtype=torch.float64))
        parameters = [w]
    elif shared:
        # Bounded 256D shared destination; initial teacher projection is fixed-seed Gaussian.
        initial = rng.normal(size=(tp.shape[1], min(256, q.shape[1]))) / np.sqrt(
            tp.shape[1]
        )
        projection = torch.nn.Parameter(tensor(initial))
        w = torch.nn.Parameter(w0 @ tensor(initial))
        b = b @ tensor(initial)
        parameters = [w, projection]
    elif residual:
        left = torch.nn.Parameter(
            torch.randn(q.shape[1], min(32, q.shape[1]), dtype=torch.float64) * 0.001
        )
        right = torch.nn.Parameter(
            torch.zeros(min(32, q.shape[1]), tp.shape[1], dtype=torch.float64)
        )
        parameters = [left, right]
    else:
        w = torch.nn.Parameter(w0.clone())
        parameters = [w]
    optimizer = torch.optim.Adam(parameters, lr=0.001)
    losses, times = [], []
    full = kind.endswith("fullkl")
    teacher_top = np.argpartition(
        -teacher_scores, min(31, teacher_scores.shape[1] - 1), axis=1
    )[:, :32]
    for step in range(steps):
        lease()
        started = time.perf_counter()
        ids = rng.choice(len(q), min(16, len(q)), replace=False)
        proto = p if native else (tp @ projection if shared else tp)
        mapped = q[ids] @ ((w0 + left @ right) if residual else w)
        if not native:
            mapped = mapped + b
        # Cosine student logits multiplied by the fixed teacher fused norm squared.
        z = torch.nn.functional.normalize(mapped, dim=1)
        proto = torch.nn.functional.normalize(proto, dim=1)
        all_logits = (
            (z @ proto.T) * float(np.sum(1 / (3 * np.array(TRAIN_SCALES)))) / 0.1
        )
        target_scores = tensor(teacher_scores[ids]) / 0.1
        if full:
            target = torch.softmax(target_scores, dim=1)
            loss = torch.nn.functional.kl_div(
                torch.log_softmax(all_logits, dim=1), target, reduction="batchmean"
            )
        else:
            student_top = torch.topk(
                all_logits.detach(), min(32, len(proto)), dim=1
            ).indices.numpy()
            per_row = []
            for j, i in enumerate(ids):
                pool = sorted(
                    set(teacher_top[i])
                    | set(student_top[j])
                    | set(rng.choice(len(proto), min(32, len(proto)), replace=False))
                    | set(gold[i])
                )
                logits = all_logits[j, pool]
                targets = target_scores[j, pool]
                if kind.endswith("sampled"):
                    per_row.append(
                        torch.nn.functional.kl_div(
                            torch.log_softmax(logits, dim=0),
                            torch.softmax(targets, dim=0),
                            reduction="sum",
                        )
                    )
                elif kind.endswith("pairwise"):
                    order = torch.argsort(targets, descending=True)
                    per_row.append(
                        torch.nn.functional.softplus(
                            logits[order[1:]] - logits[order[:-1]]
                        ).mean()
                    )
                elif gold[i]:
                    positive = [pool.index(g) for g in gold[i]]
                    per_row.append(
                        torch.logsumexp(logits, dim=0)
                        - torch.logsumexp(logits[positive], dim=0)
                    )
            loss = torch.stack(per_row).mean() if per_row else all_logits.sum() * 0
        loss = loss + 0.001 * sum(torch.mean(v**2) for v in parameters)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite distillation loss")
        losses.append(float(loss.detach()))
        times.append(time.perf_counter() - started)
    with torch.no_grad():
        linear = (w0 + left @ right if residual else w).numpy()
        offset = np.zeros(linear.shape[1]) if native else b.numpy()
        prototype_projection = projection.numpy() if shared else np.empty((0, 0))
    return dict(
        linear=linear, offset=offset, prototype_projection=prototype_projection
    ), dict(
        losses=losses,
        seconds=sum(times),
        step_seconds=times,
        steps=steps,
        batch_size=16,
        seed=seed,
        learning_rate=0.001,
        temperature=0.1,
        regularization=0.001,
        parameters=sum(v.numel() for v in parameters),
        labels_used=kind.endswith("supervised"),
        teacher_logits_used=not kind.endswith("supervised"),
        teacher_negative_mining=True,
        sampled_objective=not full,
        importance_correction=False,
        query_encoders=1,
        teacher_at_inference=False,
        prototypes="source-native" if native else "offline-three-view",
        shared_width=256 if shared else None,
    )


TRAIN_SCALES = [1.0, 1.0, 1.0]


def run(root):
    global TRAIN_SCALES
    root = Path(root)
    q, p, tq, tp, scores, gold, metadata = prepare(root)
    TRAIN_SCALES = metadata["scales"]
    directory = root / "students"
    directory.mkdir(exist_ok=True)
    registry_path = root / "student-registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    cells = [
        c
        for c in read("plan", root)["cells"]
        if c["package"] == "WP04" and c["id"].startswith("student-")
    ]
    for model in range(3):
        lease()
        fits = {}
        for kind in ("orthogonal", "ridge"):
            started = time.perf_counter()
            w, b = analytic(q[model], tq, kind)
            fits[kind] = (w, b, time.perf_counter() - started)
        for cell in [c for c in cells if c["model"] == model]:
            name, kind, seed = (cell[k] for k in ("id", "kind", "seed"))
            if name in registry:
                assert sha(registry[name]["path"]) == registry[name]["sha256"]
                continue
            lease()
            if kind in fits:
                w, b, elapsed = fits[kind]
                arrays = dict(linear=w, offset=b, prototype_projection=np.empty((0, 0)))
                diagnostic = dict(
                    seconds=elapsed,
                    steps=0,
                    parameters=int(w.size + b.size),
                    labels_used=False,
                    teacher_logits_used=False,
                    teacher_vectors_used=True,
                    query_encoders=1,
                    teacher_at_inference=False,
                    prototypes="offline-three-view",
                    seeds_identical="Analytical deterministic fit; seed copies preserve planned comparison pairing",
                )
            else:
                arrays, diagnostic = optimize(
                    q[model], p[model], tp, scores, gold, *fits["ridge"][:2], kind, seed
                )
            path = directory / (name + ".npz")
            np.savez(path, **arrays)
            registry[name] = dict(
                status="COMPLETED",
                identity=cell,
                path=str(path),
                sha256=sha(path),
                diagnostic=diagnostic,
                training_id_hash=metadata["training_id_hash"],
                inventory_hash=metadata["inventory_hash"],
                label_hash=metadata["label_hash"],
                teacher_training_hash=sha(root / "teacher-training.json"),
            )
            save(registry_path, registry)
            if (
                kind == "residual-fullkl"
                and not (root / "student-admission.json").exists()
            ):
                # First complete fixed-budget learned fit is the numerical pilot.
                remaining = sum(
                    c["kind"] not in {"orthogonal", "ridge"} and c["id"] not in registry
                    for c in cells
                )
                forecast = diagnostic["seconds"] * remaining * 1.5 * 4 + 600
                available = (
                    read("numerical-tier", root)["deadline_epoch"] - time.time() - 600
                )
                admission = dict(
                    status="ADMITTED" if forecast < available else "RESOURCE_BLOCKED",
                    pilot=name,
                    pilot_seconds=diagnostic["seconds"],
                    remaining_learned_cells=remaining,
                    safety_factor=1.5,
                    shared_projection_work_factor=4,
                    forecast_seconds=forecast,
                    available_seconds=available,
                )
                save(root / "student-admission.json", admission)
                save(
                    "docs/semantic-perception/cycle-8-student-admission.json", admission
                )
                if admission["status"] != "ADMITTED":
                    raise TimeoutError(
                        "Complete student grid is outside the cumulative numerical tier"
                    )
            print(
                json.dumps(
                    dict(
                        cell=name,
                        seconds=diagnostic["seconds"],
                        losses=diagnostic.get("losses", [])[-1:],
                    )
                ),
                flush=True,
            )
    save("docs/semantic-perception/cycle-8-student-registry.json", registry)
    save(
        "docs/semantic-perception/cycle-8-teacher-training.json",
        {
            k: v
            for k, v in metadata.items()
            if k not in {"training_ids", "inventory_ids"}
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-8")
    run(parser.parse_args().root)
