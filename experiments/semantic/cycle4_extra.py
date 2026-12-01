"""Correctly instructed final outputs, lexical references and suffix diagnostics."""

import argparse
import json
import os
import re
import resource
import time
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import LocalEmbeddingEncoder, unit

from .cycle3_corpus import nested_order
from .cycle4_corpus import load, save
from .cycle4_extract import contract_for, specs


def instruction(model):
    if model in (0, 3):
        return "Instruct: Given a sentence, retrieve relevant definitions.\nQuery:"
    if model == 2:
        return "Represent this sentence for searching relevant passages: "
    return ""


def cached(encoder, rows, path, role="query"):
    """Chunk checkpoints bound both memory and lost work after interruption."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    identity = digest([rows, asdict(encoder.contract), role])
    metadata = path / "metadata.json"
    if metadata.exists() and json.loads(metadata.read_text())["identity"] != identity:
        raise ValueError("Extra representation cache identity mismatch")
    save(
        metadata,
        dict(
            identity=identity,
            contract=asdict(encoder.contract),
            role=role,
            rows=len(rows),
        ),
    )
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["text"]].append(i)
    groups = sorted(
        grouped.values(), key=lambda ids: (len(rows[ids[0]]["text"]), ids[0])
    )
    output = np.empty((len(rows), encoder.contract.output_width), dtype=np.float32)
    times = []
    deadline = os.environ.get("ITER_CYCLE4_EXTRACTION_DEADLINE")
    deadline = (
        datetime.fromisoformat(deadline).timestamp() if deadline else float("inf")
    )
    for start in range(0, len(groups), 128):
        if time.time() >= deadline:
            raise TimeoutError(
                "Preregistered extraction wall-time tier exhausted; completed shards retained"
            )
        ids = [i for group in groups[start : start + 128] for i in group]
        shard = path / f"{start}.npz"
        if shard.exists():
            old = np.load(shard)
            if old["ids"].tolist() != ids:
                raise ValueError("Extra cache shard identity mismatch")
            values = old["vectors"]
        else:
            before = time.monotonic()
            values = encoder.encode_records([rows[i] for i in ids], role=role)[0]
            times.append(time.monotonic() - before)
            temporary = shard.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, ids=np.asarray(ids), vectors=values)
            temporary.replace(shard)
        output[ids] = values
        if start % 1024 == 0:
            print(str(path), start, len(groups), flush=True)
    return output, times


def references(root, model):
    root = Path(root)
    rows, inventory = load(root)
    selected = json.loads((root / "selection-lock.json").read_text())["selected_views"][
        str(model)
    ]
    contract = contract_for(root, model, *selected)
    encoder = LocalEmbeddingEncoder(
        str(root / "models" / str(model)), contract, threads=2, batch_size=16
    )
    # Query strings only determine which deterministic lexical references to
    # request. No labels, frequencies or final population statistics enter them.
    expressions = sorted({r["expression"] for r in rows + inventory})
    (root / "references").mkdir(exist_ok=True)
    for kind in ("isolated", "neutral"):
        prefix, suffix = (
            ("", "")
            if kind == "isolated"
            else ("The text mentions ", " in a sentence.")
        )
        items = [
            dict(text=prefix + e + suffix, start=len(prefix), end=len(prefix) + len(e))
            for e in expressions
        ]
        values, times = cached(encoder, items, root / "extras" / f"{kind}-{model}")
        np.savez(
            root / "references" / f"{kind}-{model}.npz",
            expressions=np.asarray(expressions),
            vectors=values,
            fallback=np.zeros(contract.output_width),
        )
        save(
            root / "references" / f"{kind}-{model}.json",
            dict(
                contract=asdict(contract),
                reference_template=[prefix, suffix],
                expressions=len(expressions),
                final_statistics_used=False,
                seconds=sum(times),
                position_matched=False,
                note="Fixed neutral carrier; not claimed sense-free or matched to each original mention position",
            ),
        )


def outputs(root, model):
    from .cycle4 import vectors

    root = Path(root)
    rows, inventory = load(root)
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    order = nested_order([rows[i] for i in train], 0)
    ids = sorted(
        [train[i] for i in order[:5000]]
        + [i for i, r in enumerate(rows) if r["split"] != "train"]
    )
    spec = specs()[model]
    full = json.loads((root / f"full-{model}.json").read_text())
    full_array = np.load(full["array"], mmap_mode="r")
    for representation in ("intended-output", "marked-target"):
        contract = contract_for(
            root,
            model,
            spec["layers"],
            spec["pooling"],
            representation,
            instruction(model),
        )
        encoder = LocalEmbeddingEncoder(
            str(root / "models" / str(model)), contract, threads=2, batch_size=16
        )
        compatible_final = (
            representation == "intended-output"
            and (asdict(contract) | {"instruction": ""}) == full["contracts"][1]
        )
        reused_query = compatible_final and not contract.instruction
        if reused_query:
            values, times = vectors(full, full_array, 1, np.array(ids)), []
        else:
            values, times = cached(
                encoder,
                [rows[i] for i in ids],
                root / "extras" / f"{representation}-{model}" / "query",
            )
        # Document prototypes use no query instruction. Marked-target documents
        # retain target markers, so the complete asymmetric task is explicit.
        if compatible_final:
            prototype, doc_times = (
                vectors(
                    full,
                    full_array,
                    1,
                    np.arange(len(rows), len(rows) + len(inventory)),
                ),
                [],
            )
        else:
            prototype, doc_times = cached(
                encoder,
                inventory,
                root / "extras" / f"{representation}-{model}" / "document",
                "document",
            )
        output = root / "extras" / f"{representation}-{model}.npz"
        np.savez(output, ids=np.asarray(ids), vectors=values, prototypes=prototype)
        save(
            output.with_suffix(".json"),
            dict(
                contract=asdict(contract),
                query_role="query",
                prototype_role="document",
                n=5000,
                seconds=sum(times + doc_times),
                forward_batches=encoder.forward_passes,
                tokens=encoder.tokens,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                true_late_chunking=False,
                reused_full_query=reused_query,
                reused_full_document_prototypes=compatible_final,
                reused_full_cache_sha256=full["array_sha256"]
                if compatible_final
                else None,
            ),
        )


def wic(root, model):
    root = Path(root)
    rows = json.loads((root / "wic-rows.json").read_text())
    selected = json.loads((root / "selection-lock.json").read_text())["selected_views"][
        str(model)
    ]
    encoder = LocalEmbeddingEncoder(
        str(root / "models" / str(model)),
        contract_for(root, model, *selected),
        threads=2,
        batch_size=16,
    )
    values, times = cached(encoder, rows, root / "extras" / f"wic-{model}")
    np.save(root / "extras" / f"wic-{model}.npy", values)
    save(
        root / "extras" / f"wic-{model}.json",
        dict(seconds=sum(times), rows=len(rows), contract=asdict(encoder.contract)),
    )


def diagnostic(root, model):
    root = Path(root)
    spec = specs()[model]
    deadline = os.environ.get("ITER_CYCLE4_EXTRACTION_DEADLINE")
    deadline = (
        datetime.fromisoformat(deadline).timestamp() if deadline else float("inf")
    )
    texts = [
        "The bank held the deposits for the customers.",
        "The bank bordered the river beside the water.",
        "The deposits were kept securely in the bank.",
        "The river water flowed beside the bank.",
    ]
    rows = [dict(text=t, start=t.index("bank"), end=t.index("bank") + 4) for t in texts]
    result = {}
    for representation, pool in (
        ("native-span", "mean"),
        ("intended-output", spec["pooling"]),
        ("marked-target", spec["pooling"]),
    ):
        encoder = LocalEmbeddingEncoder(
            str(root / "models" / str(model)),
            contract_for(root, model, spec["layers"], pool, representation),
            threads=2,
            batch_size=16,
        )

        def encode(records, *, current_encoder=encoder):
            if time.time() >= deadline:
                raise TimeoutError(
                    "Primary extraction deadline during encoding diagnostics"
                )
            return current_encoder.encode_records(records)[0]

        start = time.monotonic()
        batched = encode(rows)
        singles = np.concatenate([encode([r]) for r in rows])
        encoder.tokenizer.padding_side = "left"
        left = encode(rows)
        result[representation] = dict(
            contract=asdict(encoder.contract),
            seconds=time.monotonic() - start,
            suffix_cosine=float(np.sum(unit(batched[0]) * unit(batched[1]))),
            suffix_relative_difference=float(
                np.linalg.norm(batched[0] - batched[1]) / np.linalg.norm(batched[0])
            ),
            target_at_end_cosine=float(np.sum(unit(batched[2]) * unit(batched[3]))),
            right_padding_batch_max_error=float(np.max(abs(batched - singles))),
            left_padding_max_error=float(np.max(abs(batched - left))),
        )
        result[representation]["padding_parity"] = dict(
            tolerance=1e-4,
            passed=bool(
                max(np.max(abs(batched - singles)), np.max(abs(batched - left))) <= 1e-4
            ),
        )
        base_contract = encoder.contract
        prefix = instruction(model)
        if prefix:
            encoder.contract = replace(base_contract, instruction=prefix)
            instructed = encode(rows)
            result[representation]["instruction_control"] = dict(
                instruction=prefix,
                contract=asdict(encoder.contract),
                same_text_offsets_and_target=True,
                absolute_position_changes_with_prefix=True,
                per_row_cosine=np.sum(
                    unit(batched) * unit(instructed), axis=1
                ).tolist(),
                suffix_cosine=float(np.sum(unit(instructed[0]) * unit(instructed[1]))),
                target_at_end_cosine=float(
                    np.sum(unit(instructed[2]) * unit(instructed[3]))
                ),
            )
            encoder.contract = base_contract
        else:
            result[representation]["instruction_control"] = dict(
                applicable=False, reason="Provider contract has no query instruction"
            )
        if representation == "native-span":
            corpus, _ = load(root)
            selected = sorted(
                (
                    r
                    for r in corpus
                    if r["split"] == "development" and r["text"].isascii()
                ),
                key=lambda r: digest(r["id"]),
            )[:24]
            full = encode(selected)
            controls = {
                "lowercase": [r | {"text": r["text"].lower()} for r in selected]
            }
            for window in (4, 8):
                subset = []
                for row in selected:
                    tokens = list(re.finditer(r"\S+", row["text"]))
                    inside = [
                        i
                        for i, t in enumerate(tokens)
                        if t.start() < row["end"] and t.end() > row["start"]
                    ]
                    left = tokens[max(0, inside[0] - window)].start()
                    right = tokens[min(len(tokens) - 1, inside[-1] + window)].end()
                    subset.append(
                        row
                        | dict(
                            text=row["text"][left:right],
                            start=row["start"] - left,
                            end=row["end"] - left,
                        )
                    )
                controls[f"window-{window}"] = subset
            result[representation]["natural_development_controls"] = dict(
                observations=len(selected),
                ids_hash=digest([r["id"] for r in selected]),
                view="final layer mean span, separate from selected functional view",
                position_matched=False,
                window_note="Cropping also changes absolute token position; not a matched-position causal effect",
                comparisons={
                    name: dict(
                        mean_cosine=float(
                            np.mean(
                                np.sum(
                                    unit(full) * unit(encode(records)),
                                    axis=1,
                                )
                            )
                        )
                    )
                    for name, records in controls.items()
                },
                multiword_count=sum(" " in row["expression"] for row in selected),
            )
        del encode, encoder
    save(
        root / "extras" / f"diagnostic-{model}.json",
        dict(authored_fixture=True, rows=rows, representations=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["references", "outputs", "wic", "diagnostic", "all"]
    )
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    args = p.parse_args()
    Path(args.root, "extras").mkdir(exist_ok=True)
    for stage in ("references", "wic", "outputs", "diagnostic"):
        if args.stage in (stage, "all"):
            globals()[stage](args.root, args.model)
