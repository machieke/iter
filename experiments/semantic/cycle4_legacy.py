"""Frozen Cycle 3 views on fresh Cycle 4 inputs, with matched 50k training pairs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import LocalEmbeddingEncoder, RepresentationContract
from perception.transfer import PairedMoments, fit_moments

from .cycle3_corpus import nested_order
from .cycle3_extract import VIEWS
from .cycle4 import PAIRS, scores
from .cycle4_corpus import load, save
from .cycle4_extra import cached
from .cycle4_metrics import rank_rows, summary


def extract(root, previous, model):
    root, previous = Path(root), Path(previous)
    specs = json.loads((previous / "model-lock.json").read_text())
    lock = json.loads((previous / "selection-lock.json").read_text())
    spec = specs[model]
    layer, pool = VIEWS[lock["selected_views"][model]]
    pool = "first" if pool == "first-token" else pool
    local = root / "legacy-models" / str(model)
    local.mkdir(parents=True, exist_ok=True)
    files = []
    for name, checksum in spec["file_sha256"].items():
        source = (Path(spec["local_path"]) / name).resolve()
        destination = local / name
        if not destination.exists():
            destination.symlink_to(source)
        files.append(dict(name=name, sha256=checksum, bytes=source.stat().st_size))
    asset = dict(
        spec=dict(model_id=spec["model_id"], revision=spec["revision"]), files=files
    )
    save(local / "asset-lock.json", asset)
    token_files = [
        f for f in files if any(k in f["name"] for k in ("token", "vocab", "merges"))
    ]
    contract = RepresentationContract(
        spec["model_id"], spec["revision"], digest(token_files), 768, 768, layer, pool
    )
    encoder = LocalEmbeddingEncoder(str(local), contract, threads=2, batch_size=16)
    rows, inventory = load(root)
    parity_rows = rows[:3]
    full_forward = encoder.encode_records(parity_rows)[0]
    encoder.early_exit = True
    partial_forward = encoder.encode_records(parity_rows)[0]
    parity_error = float(np.max(abs(full_forward - partial_forward)))
    if parity_error > 1e-5:
        raise AssertionError(
            "Early-layer execution differs from the frozen full-forward representation"
        )
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    order = train[nested_order([rows[i] for i in train], 0)][:50000]
    ids = sorted(
        order.tolist() + [i for i, r in enumerate(rows) if r["split"] != "train"]
    )
    values, times = cached(
        encoder, [rows[i] for i in ids], root / "legacy-cache" / f"query-{model}"
    )
    prototype, ptimes = cached(
        encoder, inventory, root / "legacy-cache" / f"prototype-{model}"
    )
    path = root / "legacy-cache" / f"vectors-{model}.npz"
    np.savez(
        path,
        ids=np.asarray(ids),
        vectors=values,
        prototypes=prototype,
        training_ids=order,
    )
    save(
        path.with_suffix(".json"),
        dict(
            contract=asdict(contract),
            selection="Frozen Cycle 3 development selection",
            previous_selection_id=lock["selection_id"],
            fresh_inputs=True,
            training_n=50000,
            training_hash=digest([rows[i]["id"] for i in order]),
            seconds=sum(times + ptimes),
            execution="Stop after the frozen selected layer; preceding computation is unchanged",
            full_forward_parity_max_absolute_error=parity_error,
        ),
    )


def fit(root):
    root = Path(root)
    rows, _ = load(root)
    cache = {m: np.load(root / "legacy-cache" / f"vectors-{m}.npz") for m in range(3)}
    report = {}
    for a, b in PAIRS:
        ids = cache[a]["training_ids"]
        if not np.array_equal(ids, cache[b]["training_ids"]):
            raise ValueError("Legacy matched-pair order differs")
        x = cache[a]["vectors"][np.searchsorted(cache[a]["ids"], ids)]
        y = cache[b]["vectors"][np.searchsorted(cache[b]["ids"], ids)]
        linear, offset, info = fit_moments(PairedMoments.from_arrays(x, y))
        path = root / "legacy-cache" / f"map-{a}-{b}.npz"
        np.savez(path, linear=linear, offset=offset)
        report[f"{a}-{b}"] = dict(
            file=str(path),
            diagnostics=info,
            training_hash=digest([rows[i]["id"] for i in ids]),
            n=len(ids),
        )
        linear, offset, info = fit_moments(
            PairedMoments.from_arrays(x[:5000], y[:5000])
        )
        path = root / "legacy-cache" / f"map-{a}-{b}-5000.npz"
        np.savez(path, linear=linear, offset=offset)
        report[f"{a}-{b}-5000"] = dict(
            file=str(path),
            diagnostics=info,
            n=5000,
            training_hash=digest([rows[i]["id"] for i in ids[:5000]]),
        )
    save(root / "legacy-fit-manifest.json", report)


def evaluate(root):
    root = Path(root)
    if not (root / "calibration-lock.json").exists():
        raise ValueError("Primary methods must be locked before final scoring")
    rows, inventory = load(root, final=True)
    ids = np.array([i for i, r in enumerate(rows) if r["split"] == "evaluation"])
    rr = [rows[i] for i in ids]
    strict = np.array([i for i, r in enumerate(rr) if r["track"] == "source_disjoint"])
    cache = {m: np.load(root / "legacy-cache" / f"vectors-{m}.npz") for m in range(3)}
    methods = {}
    for m in range(3):
        q = cache[m]["vectors"][np.searchsorted(cache[m]["ids"], ids)]
        methods[f"native-{m}"] = scores(q, cache[m]["prototypes"])
    for a, b in PAIRS:
        map = np.load(root / "legacy-cache" / f"map-{a}-{b}.npz")
        q = (
            cache[a]["vectors"][np.searchsorted(cache[a]["ids"], ids)] @ map["linear"]
            + map["offset"]
        )
        methods[f"transfer-{a}-{b}"] = scores(q, cache[b]["prototypes"])
        fit = np.load(root / "legacy-cache" / f"map-{a}-{b}-5000.npz")
        q = (
            cache[a]["vectors"][np.searchsorted(cache[a]["ids"], ids)] @ fit["linear"]
            + fit["offset"]
        )
        methods[f"transfer-{a}-{b}-5000"] = scores(q, cache[b]["prototypes"])
    report = {}
    rank_dir = root / "legacy-ranks"
    rank_dir.mkdir(exist_ok=True)
    for name, value in methods.items():
        gated, ungated = (
            rank_rows(value, rr, inventory, True),
            rank_rows(value, rr, inventory, False),
        )
        np.savez(
            rank_dir / (name + ".npz"),
            correct=gated["correct"],
            mrr=ungated["mrr"],
            best=gated["best"],
            known=gated["known"],
        )
        report[name] = {
            track: {
                policy: summary(
                    value[subset], [rr[i] for i in subset], inventory, policy == "gated"
                )
                for policy in ("gated", "ungated")
            }
            for track, subset in (
                ("all", np.arange(len(ids))),
                ("source_disjoint", strict),
            )
        }
    save(
        root / "legacy-results.json",
        dict(
            width=768,
            fresh_inputs=True,
            training_sizes=[5000, 50000],
            selection="Frozen Cycle 3 views",
            methods=report,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "fit", "evaluate"])
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--previous", default=".semantic/cycle-3")
    p.add_argument("--model", type=int)
    args = p.parse_args()
    extract(
        args.root, args.previous, args.model
    ) if args.stage == "extract" else globals()[args.stage](args.root)
