"""CPU-bounded, resumable multi-layer gold-span extraction for Cycle 3."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import SemanticSpace, digest, record

LAYERS = (1, 3, 6, 9, 12)
VIEWS = [(layer, pool) for layer in LAYERS for pool in ("mean", "first-token")] + [
    (12, "sentence-mean")
]


def load_rows(root):
    root = Path(root)
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    inventory = json.loads((root / "inventory.json").read_text())
    return rows, inventory


def span_indices(offsets, start, end, text):
    indices = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
    if not indices or any(
        not text[p].isspace()
        and not any(offsets[i][0] <= p < offsets[i][1] for i in indices)
        for p in range(start, end)
    ):
        raise ValueError("Incomplete target coverage")
    return indices


def space_for(spec, view, versions):
    layer, pooling = VIEWS[view]
    return SemanticSpace(
        spec["model_id"],
        spec["revision"],
        str(layer),
        pooling,
        768,
        normalization="none",
        preprocessing="semcor-spaced-words-v1:" + digest(versions),
    )


def extract(
    root, model_index, threads=4, batch_size=8, shard_contexts=128, max_seconds=10800
):
    import tokenizers
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    root = Path(root)
    specs = json.loads((root / "model-lock.json").read_text())
    spec = specs[model_index]
    rows, inventory = load_rows(root)
    items = rows + [r | {"context_id": "inventory:" + r["id"]} for r in inventory]
    versions = {
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "tokenizer_revision": spec["revision"],
        "format": "cycle3-shards-v1",
    }
    key = digest([items, spec, versions, VIEWS])
    out = root / "representations" / key
    out.mkdir(parents=True, exist_ok=True)
    link = root / f"model-{model_index}.json"
    if (out / "complete.json").exists():
        link.write_text((out / "complete.json").read_text())
        print("Cache complete", model_index, flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(
        spec["local_path"],
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    model = AutoModel.from_pretrained(
        spec["local_path"],
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).eval()
    if model.config.hidden_size != 768 or not tokenizer.is_fast:
        raise ValueError("Expected native width 768 and fast offsets")
    contexts = defaultdict(list)
    for i, row in enumerate(items):
        contexts[row["context_id"]].append(i)
    groups = sorted(
        contexts.values(),
        key=lambda ids: (len(items[ids[0]]["text"]), items[ids[0]]["context_id"]),
    )
    started = time.monotonic()
    for shard_index, offset in enumerate(range(0, len(groups), shard_contexts)):
        destination = out / f"shard-{shard_index:05d}.npz"
        metadata = destination.with_suffix(".json")
        if destination.exists() and metadata.exists():
            if (
                hashlib.sha256(destination.read_bytes()).hexdigest()
                != json.loads(metadata.read_text())["sha256"]
            ):
                raise ValueError("Shard integrity mismatch")
            continue
        if time.monotonic() - started > max_seconds:
            raise TimeoutError(
                "Extraction budget reached; completed shards are resumable"
            )
        chunk = groups[offset : offset + shard_contexts]
        ids = [i for g in chunk for i in g]
        positions = {i: j for j, i in enumerate(ids)}
        result = np.full((len(VIEWS), len(ids), 768), np.nan, dtype=np.float32)
        errors, passes = [], 0
        begin = time.monotonic()
        for batch_offset in range(0, len(chunk), batch_size):
            batch = chunk[batch_offset : batch_offset + batch_size]
            texts = [items[g[0]]["text"] for g in batch]
            tokens = tokenizer(
                texts,
                padding=True,
                truncation=False,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            if tokens["input_ids"].shape[1] > min(512, tokenizer.model_max_length):
                # Retry individual contexts so one long input cannot discard its neighbors.
                work = [[g] for g in batch]
            else:
                work = [batch]
            for subbatch in work:
                text_values = [items[g[0]]["text"] for g in subbatch]
                tok = tokenizer(
                    text_values,
                    padding=True,
                    truncation=False,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                if tok["input_ids"].shape[1] > min(512, tokenizer.model_max_length):
                    errors.extend(
                        {"id": items[i]["id"], "reason": "token_budget"}
                        for g in subbatch
                        for i in g
                    )
                    continue
                offsets = tok.pop("offset_mapping").tolist()
                with torch.inference_mode():
                    output = model(**tok, output_hidden_states=True)
                passes += 1
                hidden = {
                    layer: output.hidden_states[layer].cpu().float().numpy()
                    for layer in LAYERS
                }
                for b, group in enumerate(subbatch):
                    valid_tokens = tok["attention_mask"][b].numpy().astype(bool)
                    for i in group:
                        row = items[i]
                        try:
                            indices = span_indices(
                                offsets[b], row["start"], row["end"], row["text"]
                            )
                        except ValueError:
                            errors.append({"id": row["id"], "reason": "span_coverage"})
                            continue
                        for view, (layer, pool) in enumerate(VIEWS):
                            values = hidden[layer][b]
                            vector = (
                                values[indices].mean(0)
                                if pool == "mean"
                                else values[indices[0]]
                                if pool == "first-token"
                                else values[valid_tokens].mean(0)
                            )
                            result[view, positions[i]] = vector
                del output, hidden
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, ids=np.asarray(ids), vectors=result)
        temporary.replace(destination)
        meta = {
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "seconds": time.monotonic() - begin,
            "contexts": len(chunk),
            "mentions": len(ids),
            "forward_batches": passes,
            "errors": errors,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        metadata.write_text(json.dumps(meta, sort_keys=True) + "\n")
        print(
            json.dumps(
                {
                    "model": model_index,
                    "shard": shard_index,
                    "contexts_done": offset + len(chunk),
                    "total_contexts": len(groups),
                    "seconds": round(meta["seconds"], 2),
                    "errors": len(errors),
                }
            ),
            flush=True,
        )
    array_path = out / "vectors.npy"
    array = np.lib.format.open_memmap(
        array_path, mode="w+", dtype=np.float32, shape=(len(VIEWS), len(items), 768)
    )
    array[:] = np.nan
    shard_meta = []
    for path in sorted(out.glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            array[:, shard["ids"], :] = shard["vectors"]
        shard_meta.append(json.loads(path.with_suffix(".json").read_text()))
    array.flush()
    summary = {
        "cache_key": key,
        "array": str(array_path),
        "rows": len(rows),
        "inventory": len(inventory),
        "spec": spec,
        "versions": versions,
        "spaces": [record(space_for(spec, v, versions)) for v in range(len(VIEWS))],
        "seconds": sum(m["seconds"] for m in shard_meta),
        "contexts": sum(m["contexts"] for m in shard_meta),
        "forward_batches": sum(m["forward_batches"] for m in shard_meta),
        "errors": [e for m in shard_meta for e in m["errors"]],
        "peak_rss_kib": max(m["peak_rss_kib"] for m in shard_meta),
        "array_bytes": array_path.stat().st_size,
        "array_sha256": hashlib.file_digest(
            array_path.open("rb"), "sha256"
        ).hexdigest(),
        "shard_hashes": [m["sha256"] for m in shard_meta],
    }
    (out / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    link.write_text(json.dumps(summary, indent=2) + "\n")
    print("Complete", model_index, summary["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    parser.add_argument("--model", type=int, required=True, choices=range(3))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    extract(
        args.root,
        args.model,
        args.threads,
        args.batch_size,
        max_seconds=args.max_seconds,
    )
