"""Resumable, shared-context extraction; no final labels are loaded here."""

import argparse
import hashlib
import json
import os
import resource
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import LocalEmbeddingEncoder, RepresentationContract

from .cycle3_corpus import nested_order
from .cycle4_corpus import load, save


def specs():
    return json.loads(Path(__file__).with_name("cycle4-models.json").read_text())


def views_for(spec):
    depths = sorted(
        {max(1, round(spec["layers"] * f)) for f in (0.1, 0.25, 0.5, 0.75, 1)}
    )
    return [(layer, pool) for layer in depths for pool in ("mean", "first", "last")] + [
        (spec["layers"], spec["pooling"])
    ]


def contract_for(
    root,
    model,
    layer,
    pool,
    representation="native-span",
    instruction="",
    normalization="none",
):
    spec = specs()[model]
    lock = json.loads(
        (Path(root) / "models" / str(model) / "asset-lock.json").read_text()
    )
    tokenizer_hash = digest(
        [
            f
            for f in lock["files"]
            if "token" in f["name"] or "vocab" in f["name"] or "merges" in f["name"]
        ]
    )
    return RepresentationContract(
        spec["model_id"],
        spec["revision"],
        tokenizer_hash,
        spec["hidden_width"],
        spec["output_width"],
        layer,
        pool,
        representation=representation,
        instruction=instruction,
        normalization=normalization,
        causal=spec["causal"],
    )


def extract(
    root,
    model,
    phase="pilot",
    max_seconds=14400,
    threads=4,
    batch_size=8,
    training_size=50000,
    reuse_partial=None,
    calibration_size=2400,
    bounded_highwidth=False,
):
    root = Path(root)
    spec = specs()[model]
    rows, inventory = load(root)
    items = rows + [r | {"context_id": "inventory:" + r["id"]} for r in inventory]
    train_ids = [i for i, r in enumerate(rows) if r["split"] == "train"]
    order = nested_order([rows[i] for i in train_ids], 0)
    pilot_ids = (
        [
            train_ids[i]
            for i in order[: min(training_size, 25000) if model == 3 else 25000]
        ]
        + [i for i, r in enumerate(rows) if r["split"] == "development"]
        + list(range(len(rows), len(items)))
    )
    all_views = views_for(spec)
    if phase == "pilot":
        ids, views = sorted(pilot_ids), all_views
    else:
        lock_name = (
            "highwidth-selection-lock.json" if model == 3 else "selection-lock.json"
        )
        lock = json.loads((root / lock_name).read_text())
        selected = lock["selected_views"][str(model)]
        ids, views = list(range(len(items))), [tuple(selected), all_views[-1]]
        if model == 3 and bounded_highwidth and selected[0] < spec["layers"]:
            views = [tuple(selected)]
        if model == 3:
            # The high-width tier prioritizes every size through 50k in both
            # directions. Additional seeds require a separately budgeted cache.
            calibration = sorted(
                (i for i, r in enumerate(rows) if r["split"] == "calibration"),
                key=lambda i: digest(rows[i]["id"]),
            )[:calibration_size]
            ids = sorted(
                [train_ids[i] for i in order[:training_size]]
                + [
                    i
                    for i, r in enumerate(rows)
                    if r["split"] not in {"train", "calibration"}
                ]
                + calibration
                + list(range(len(rows), len(items)))
            )
    contracts = [
        contract_for(
            root,
            model,
            layer,
            pool,
            "native-span" if pool in {"mean", "first", "last"} else "intended-output",
        )
        for layer, pool in views
    ]
    key = digest(
        [digest(items), [asdict(c) for c in contracts], ids, phase, "float32-cache-v2"]
    )
    out = root / "representations" / key
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "extraction-plan.json",
        dict(
            ids=ids,
            views=views,
            contracts=[asdict(c) for c in contracts],
            cache_key=key,
            phase=phase,
        ),
    )
    summary_path = root / f"{phase}-{model}.json"
    if (out / "complete.json").exists():
        summary_path.write_text((out / "complete.json").read_text())
        print("Already complete", phase, model)
        return
    array_path = out / "vectors.npy"
    positions = {identifier: index for index, identifier in enumerate(ids)}
    fresh = not array_path.exists()
    array = np.lib.format.open_memmap(
        array_path,
        mode="w+" if fresh else "r+",
        dtype=np.float32,
        shape=(len(views), len(ids), spec["output_width"]),
    )
    if fresh:
        array[:] = np.nan
    completed = set()
    for path in out.glob("shard-*.json"):
        meta = json.loads(path.read_text())
        subset = array[:, [positions[i] for i in meta["ids"]]]
        if hashlib.sha256(subset.tobytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Corrupt completed extraction shard")
        completed.update(meta["ids"])
    reused_partial_rows = 0
    if reuse_partial:
        prior = Path(reuse_partial)
        plan = json.loads((prior / "extraction-plan.json").read_text())
        expected = digest(
            [
                digest(items),
                plan["contracts"],
                plan["ids"],
                plan["phase"],
                "float32-cache-v2",
            ]
        )
        if expected != plan["cache_key"] or plan["contracts"] != [
            asdict(c) for c in contracts
        ]:
            raise ValueError("Partial cache identity mismatch")
        old = np.load(prior / "vectors.npy", mmap_mode="r")
        old_positions = {
            identifier: index for index, identifier in enumerate(plan["ids"])
        }
        for path in sorted(prior.glob("shard-*.json")):
            meta = json.loads(path.read_text())
            subset = old[:, [old_positions[i] for i in meta["ids"]]]
            if hashlib.sha256(subset.tobytes()).hexdigest() != meta["sha256"]:
                raise ValueError("Corrupt partial cache shard")
            common_ids = [
                i for i in meta["ids"] if i in positions and i not in completed
            ]
            if not common_ids:
                continue
            copied = old[:, [old_positions[i] for i in common_ids]]
            array[:, [positions[i] for i in common_ids]] = copied
            array.flush()
            save(
                out / ("shard-reused-" + digest(common_ids)[:20] + ".json"),
                dict(
                    ids=common_ids,
                    sha256=hashlib.sha256(copied.tobytes()).hexdigest(),
                    seconds=0,
                    tokens=0,
                    forward_batches=0,
                    contexts=0,
                    reused_from=str(path),
                    original_seconds=meta["seconds"],
                ),
            )
            completed.update(common_ids)
            reused_partial_rows += len(common_ids)
        del old
    # A fully validated bounded high-width tier can be expanded without repeating
    # its query and prototype work. Never publish an incomplete larger cache.
    previous_full = None
    if phase == "full" and summary_path.exists():
        candidate = json.loads(summary_path.read_text())
        if candidate["cache_key"] != key and candidate["views"] == [
            list(v) for v in views
        ]:
            previous_full = candidate
    if previous_full:
        old = np.load(previous_full["array"], mmap_mode="r")
        common = [i for i in previous_full["ids"] if i in positions]
        old_positions = (
            np.searchsorted(previous_full["ids"], common)
            if previous_full.get("compact", False)
            else common
        )
        for v in range(len(views)):
            array[v, [positions[i] for i in common]] = old[v, old_positions]
        completed.update(common)
        del old
    if phase == "full" and (root / f"pilot-{model}.json").exists():
        pilot = json.loads((root / f"pilot-{model}.json").read_text())
        old = np.load(pilot["array"], mmap_mode="r")
        old_views = [tuple(x) for x in pilot["views"]]
        old_ids = (
            list(range(len(pilot["ids"])))
            if pilot.get("compact", False)
            else pilot["ids"]
        )
        for i in range(len(views)):
            array[i, [positions[j] for j in pilot["ids"]]] = old[
                old_views.index(tuple(views[i])), old_ids
            ]
        completed.update(pilot["ids"])
        del old
    grouped = defaultdict(list)
    for i in ids:
        if i not in completed:
            grouped[items[i]["text"]].append(i)
    groups = sorted(
        grouped.values(), key=lambda g: (len(items[g[0]]["text"]), items[g[0]]["id"])
    )
    encoder = LocalEmbeddingEncoder(
        str(root / "models" / str(model)),
        contracts[0],
        threads=threads,
        batch_size=batch_size,
    )
    start = time.monotonic()
    deadline = os.environ.get("ITER_CYCLE4_EXTRACTION_DEADLINE")
    deadline = (
        datetime.fromisoformat(deadline).timestamp() if deadline else float("inf")
    )
    encoder._load()
    cold = time.monotonic() - start
    parity_error = None
    if model == 3 and bounded_highwidth and phase == "full" and len(views) == 1:
        parity_rows = [items[i] for i in ids[:3]]
        full_forward = encoder.encode_records(parity_rows, views)
        encoder.early_exit = True
        early_forward = encoder.encode_records(parity_rows, views)
        parity_error = float(np.max(abs(full_forward - early_forward)))
        if parity_error > 1e-5:
            raise AssertionError(
                "Bounded high-width early exit failed full-forward parity"
            )
    print("Loaded", model, cold, "contexts", len(groups), flush=True)
    for chunk_number, offset in enumerate(range(0, len(groups), 128)):
        if time.monotonic() - start > max_seconds or time.time() >= deadline:
            raise TimeoutError("Extraction resource tier exhausted; shards retained")
        chunk = [i for group in groups[offset : offset + 128] for i in group]
        begin = time.monotonic()
        tokens_before, passes_before = encoder.tokens, encoder.forward_passes
        values = encoder.encode_records([items[i] for i in chunk], views)
        array[:, [positions[i] for i in chunk]] = values
        array.flush()
        meta = dict(
            ids=chunk,
            sha256=hashlib.sha256(values.tobytes()).hexdigest(),
            seconds=time.monotonic() - begin,
            tokens=encoder.tokens - tokens_before,
            forward_batches=encoder.forward_passes - passes_before,
            contexts=len(groups[offset : offset + 128]),
        )
        # IDs, rather than a loop index, make a resumed shard name immutable.
        save(out / ("shard-" + digest(chunk)[:20] + ".json"), meta)
        print(
            json.dumps(
                dict(
                    model=model,
                    phase=phase,
                    contexts_done=offset + meta["contexts"],
                    contexts_total=len(groups),
                    seconds=meta["seconds"],
                )
            ),
            flush=True,
        )
    for offset in range(0, len(ids), 1024):
        if not np.isfinite(array[:, offset : offset + 1024]).all():
            raise ValueError("Incomplete extraction")
    metas = [json.loads(p.read_text()) for p in out.glob("shard-*.json")]
    with array_path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    summary = dict(
        model=model,
        spec=spec,
        phase=phase,
        cache_key=key,
        array=str(array_path),
        array_sha256=checksum,
        array_bytes=array_path.stat().st_size,
        views=views,
        contracts=[asdict(c) for c in contracts],
        ids=ids,
        compact=True,
        rows=len(rows),
        inventory=len(inventory),
        cold_load_seconds=cold,
        seconds=sum(x["seconds"] for x in metas),
        tokens=sum(x["tokens"] for x in metas),
        forward_batches=sum(x["forward_batches"] for x in metas),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        reused_pilot_rows=len(pilot_ids) if phase == "full" else 0,
        reused_previous_full_rows=len(common) if previous_full else 0,
        reused_partial_rows=reused_partial_rows,
        highwidth_calibration_size=calibration_size if model == 3 else None,
        early_exit=encoder.early_exit,
        full_forward_parity_max_absolute_error=parity_error,
        threads=threads,
        batch_size=batch_size,
        highwidth_training_size=training_size if model == 3 else None,
    )
    save(out / "complete.json", summary)
    save(summary_path, summary)
    print("Complete", phase, model, summary["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    p.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    p.add_argument("--max-seconds", type=int, default=14400)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--training-size", type=int, choices=[5000, 25000, 50000], default=50000
    )
    p.add_argument("--reuse-partial")
    p.add_argument("--calibration-size", type=int, choices=[0, 512, 2400], default=2400)
    p.add_argument("--bounded-highwidth", action="store_true")
    args = p.parse_args()
    extract(
        args.root,
        args.model,
        args.phase,
        args.max_seconds,
        args.threads,
        args.batch_size,
        args.training_size,
        args.reuse_partial,
        args.calibration_size,
        args.bounded_highwidth,
    )
