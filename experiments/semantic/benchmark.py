"""Run from the repo root: python -m experiments.semantic.benchmark --help."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np

from perception.alignment import (
    TransformationRegistry,
    evaluate_transitivity,
    fit_alignment,
    fit_pca,
    normalize,
)
from perception.calibration import fit_calibrator
from perception.context import assemble_context, span
from perception.contracts import UNKNOWN, Evidence, Message, digest, record
from perception.encoders import TransformerEncoder
from perception.evaluation import (
    BASELINES,
    bootstrap_accuracy,
    classification_metrics,
    validate_splits,
)
from perception.memory import WorkingMemory

from .corpus import build_corpus


def distribution(features, calibrator=None):
    memory = WorkingMemory()
    memory.activate("target", features)
    if calibrator:
        memory.add_evidence(
            Evidence(
                "calibration",
                "target",
                "benchmark",
                calibrator.likelihoods(features),
                1.0,
                "single-context",
                calibrator.calibration_id,
                ["benchmark-observation"],
            )
        )
    return {h.candidate_concept_id: h.probability for h in memory.hypotheses["target"]}


def encode_rows(encoder, rows, definitions):
    vectors, prototypes, durations = [], [], []
    for row in rows:
        message = Message(
            row["id"],
            "fixture",
            "authored-fixture",
            "2026-12-01T00:00:00Z",
            row["text"],
            "benchmark",
        )
        start = row["text"].casefold().index(row["expression"].casefold())
        target = span(message, start, start + len(row["expression"]))
        # A second span verifies several pooled spans share one native forward pass.
        clause = span(message, 0, len(message.content), "EVENT")
        before, started = encoder.forward_passes, time.monotonic()
        embeddings = encoder.encode_spans(
            assemble_context(message, []), [target, clause]
        )
        durations.append(time.monotonic() - started)
        assert encoder.forward_passes == before + 1 and len(embeddings) == 2
        vectors.append(embeddings[0].vector)
    for definition in definitions:
        text = definition["definitions"][0]
        alias = definition["aliases"][0]
        message = Message(
            definition["concept_id"],
            "definition",
            "authored-fixture",
            "2026-12-01T00:00:00Z",
            text,
            "inventory",
        )
        start = text.casefold().index(alias.casefold())
        prototypes.append(
            encoder.encode_spans(
                assemble_context(message, []),
                [span(message, start, start + len(alias))],
            )[0].vector
        )
    return np.asarray(vectors), np.asarray(prototypes), embeddings[0].space, durations


def main():
    parser = argparse.ArgumentParser(
        description="Small native-model smoke benchmark, not the full research evaluation"
    )
    parser.add_argument("--output", default=".semantic/benchmark")
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Download the pinned public model weights",
    )
    parser.add_argument("--projection-dimension", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, inventory = build_corpus()
    counts = validate_splits(rows)
    (output / "corpus.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    model_specs = json.loads(Path(__file__).with_name("models.json").read_text())
    arrays, prototype_arrays, spaces, timings = [], [], [], []
    for index, spec in enumerate(model_specs):
        print("Encoding " + spec["model_id"], flush=True)
        cache = output / ("model-" + str(index) + ".npz")
        metadata = output / ("model-" + str(index) + ".json")
        cache_key = digest([rows, inventory, spec])
        if (
            cache.exists()
            and metadata.exists()
            and json.loads(metadata.read_text())["cache_key"] == cache_key
        ):
            from perception.contracts import SemanticSpace

            data = np.load(cache, allow_pickle=False)
            meta = json.loads(metadata.read_text())
            vectors, prototypes, space, durations = (
                data["vectors"],
                data["prototypes"],
                SemanticSpace(**meta["space"]),
                meta["durations"],
            )
        else:
            encoder = TransformerEncoder(
                **spec, local_files_only=not args.allow_downloads
            )
            vectors, prototypes, space, durations = encode_rows(
                encoder, rows, inventory
            )
            np.savez_compressed(cache, vectors=vectors, prototypes=prototypes)
            metadata.write_text(
                json.dumps(
                    {
                        "cache_key": cache_key,
                        "space": record(space),
                        "durations": durations,
                        "forward_passes": encoder.forward_passes,
                    },
                    indent=2,
                )
            )
            del encoder
        arrays.append(vectors)
        prototype_arrays.append(prototypes)
        spaces.append(space)
        timings.append(
            {
                "model": spec["model_id"],
                "seconds": sum(durations),
                "p50_seconds": float(np.median(durations)),
                "p95_seconds": float(np.quantile(durations, 0.95)),
            }
        )
    train = np.array([r["split"] == "train" for r in rows])
    evaluation = np.array([r["split"] == "evaluation" for r in rows])
    train_hash = digest([r for r in rows if r["split"] == "train"])
    registry = TransformationRegistry(output / "transformations")
    projections = [
        fit_pca(x[train], space.space_id, args.projection_dimension, train_hash)
        for x, space in zip(arrays, spaces)
    ]
    projected = [p.apply(x, s.space_id) for p, x, s in zip(projections, arrays, spaces)]
    maps = {}
    for i, p in enumerate(projections):
        registry.register(p)
        for j in range(len(projections)):
            if i != j:
                transform = fit_alignment(
                    projected[i][train],
                    projected[j][train],
                    p.target_space_id,
                    projections[j].target_space_id,
                    train_hash,
                    centered=True,
                )
                registry.register(transform)
                maps[i, j] = transform
    transitivity = evaluate_transitivity(
        maps[0, 1],
        maps[1, 2],
        maps[0, 2],
        maps[2, 0],
        projected[0][evaluation],
        projected[1][evaluation],
        projected[2][evaluation],
    )
    reference_prototypes = projections[0].apply(prototype_arrays[0], spaces[0].space_id)
    native_scores = [
        normalize(x) @ normalize(p).T for x, p in zip(arrays, prototype_arrays)
    ]
    aligned_scores = [normalize(projected[0]) @ normalize(reference_prototypes).T] + [
        normalize(maps[i, 0].apply(projected[i], projections[i].target_space_id))
        @ normalize(reference_prototypes).T
        for i in range(1, len(projected))
    ]
    matrices = {
        "B0": np.zeros_like(native_scores[0]),
        "B1": native_scores[0],
        "B3": np.mean(native_scores, axis=0),
        "B4": np.mean(aligned_scores, axis=0),
    }
    results = {}
    for baseline, scores in matrices.items():
        examples = []
        for index, row in enumerate(rows):
            candidates = {
                c["concept_id"]: {"lexical": 1.0, "score": float(scores[index, j])}
                for j, c in enumerate(inventory)
                if row["expression"] in c["aliases"]
            }
            candidates[UNKNOWN] = {"unknown": 1.0}
            examples.append(
                {"id": row["id"], "label": row["label"], "candidates": candidates}
            )
        calibrator = (
            None
            if baseline == "B0"
            else fit_calibrator(
                [
                    example
                    for example, row in zip(examples, rows)
                    if row["split"] == "calibration"
                ],
                ["lexical", "score", "unknown"],
                training_ids=[r["id"] for r in rows if r["split"] == "train"],
                domain="authored-smoke-only",
            )
        )
        if calibrator:
            calibrator.required_space_ids = (
                [spaces[0].space_id]
                if baseline == "B1"
                else [s.space_id for s in spaces]
                if baseline == "B3"
                else [p.target_space_id for p in projections]
            )
            calibrator.candidate_policy = "alias-gated-v1"
            (output / (baseline + "-calibration.json")).write_text(
                json.dumps(record(calibrator), indent=2)
            )
        predictions = [
            distribution(example["candidates"], calibrator)
            for example, row in zip(examples, rows)
            if row["split"] == "evaluation"
        ]
        labels = [r["label"] for r in rows if r["split"] == "evaluation"]
        results[baseline] = {
            "description": BASELINES[baseline],
            "status": "measured",
            "metrics": classification_metrics(predictions, labels),
            "accuracy_interval": bootstrap_accuracy(predictions, labels),
            "predictions": predictions,
        }
    for baseline in ("B2", "B5", "B6"):
        results[baseline] = {
            "description": BASELINES[baseline],
            "status": "not_measured",
            "reason": "Requires progressive relational annotations and a verified PLN integration; no substitute score is reported.",
        }
    report = {
        "scope": "small authored smoke benchmark; no improvement claim",
        "dataset_hash": digest(rows),
        "splits": counts,
        "expressions": 12,
        "models": model_specs,
        "spaces": [record(s) for s in spaces],
        "projection_dimension": args.projection_dimension,
        "projection_metrics": [p.validation_metrics for p in projections],
        "transitivity": transitivity,
        "baselines": results,
        "timings": timings,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": args.threads,
        },
        "limitations": [
            "60 authored sentences, not the requested large corpus",
            "12 expressions and 15 held-out observations",
            "definitions of held-out concepts are in the retrieval inventory",
            "different model dimensions require lossy independently fitted PCA projections",
            "models have independently trained weights but partly overlapping pretraining data",
            "no validated PLN backend on this machine",
            "no full B0-B6 comparison",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # A directly runnable, opt-in native ensemble configuration for this fixture inventory.
    runtime_inventory = []
    for j, concept in enumerate(inventory):
        runtime_inventory.append(
            dict(
                concept,
                semantic_prototypes=[
                    {
                        "space_id": space.space_id,
                        "vector": prototype_arrays[i][j].tolist(),
                        "observation_ids": ["definition:" + concept["concept_id"]],
                        "domain": "authored-smoke-only",
                    }
                    for i, space in enumerate(spaces)
                ],
            )
        )
    (output / "runtime-concepts.json").write_text(
        json.dumps(runtime_inventory, indent=2) + "\n"
    )
    runtime = {
        "schema_version": 1,
        "database": "runtime.sqlite3",
        "concepts": "runtime-concepts.json",
        "calibration": "B3-calibration.json",
        "calibration_confidence": 0.5,
        "encoders": [
            dict(spec, kind="transformer", local_files_only=True)
            for spec in model_specs
        ],
        "budget_seconds": 60,
        "max_operations": 4,
        "max_spans": 16,
        "context_chars": 2000,
        "context_messages": 4,
    }
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "splits": counts,
                "accuracy": {
                    b: r["metrics"]["accuracy"]
                    for b, r in results.items()
                    if r["status"] == "measured"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
