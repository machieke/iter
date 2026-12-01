"""Cycle 2: python -m experiments.semantic.research_cycle --help.

Fixed protocol: docs/semantic-perception/cycle-2-protocol.md. All model calls are
local; evaluation labels never select a model, map, dimension or calibrator.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from perception.alignment import (
    TransformationRegistry,
    alignment_quality,
    evaluate_transitivity,
    fit_alignment,
    fit_pca,
    normalize,
)
from perception.calibration import (
    RELATIVE_FEATURES,
    fit_calibrator,
    fit_regularized_calibrator,
    relative_features,
)
from perception.context import assemble_context, span
from perception.contracts import (
    UNKNOWN,
    Evidence,
    Message,
    SemanticSpace,
    digest,
    record,
)
from perception.encoders import TransformerEncoder
from perception.evaluation import (
    classification_metrics,
    paired_group_interval,
    selective_risk,
    soft_target_metrics,
)
from perception.memory import WorkingMemory

from .benchmark import encode_rows
from .corpus import build_corpus
from .progressive_corpus import build_progressive_corpus


def build_context(row, raw_repeat=False):
    messages = [Message(**m) for m in row["messages"]]
    if raw_repeat:
        messages = [replace(m, provenance={}) for m in messages]
    context = assemble_context(
        messages[-1], messages[:-1], max_chars=6000, max_messages=16
    )
    mention = next(m for m in messages if m.message_id == row["target_message_id"])
    return context, span(mention, row["target_start"], row["target_end"], "CONCEPT")


def encode_progressive(encoder, rows, inventory):
    vectors, raw, cache = [], [], {}
    for row in rows:
        for repeated, destination in ((False, vectors), (True, raw)):
            context, target = build_context(row, repeated)
            position = context.locate(
                target.message_id, target.start_offset, target.end_offset
            )
            key = digest([context.text, position])
            if key not in cache:
                cache[key] = encoder.encode_spans(context, [target])[0].vector
            destination.append(cache[key])
    prototypes = []
    for concept in inventory:
        text, alias = concept["definitions"][0], concept["aliases"][0]
        message = Message(
            concept["concept_id"],
            "definition",
            "fixture",
            "2026-12-01T00:00:00Z",
            text,
            "inventory",
        )
        start = text.casefold().index(alias.casefold())
        embedding = encoder.encode_spans(
            assemble_context(message, []), [span(message, start, start + len(alias))]
        )[0]
        prototypes.append(embedding.vector)
    return (
        np.array(vectors),
        np.array(raw),
        np.array(prototypes),
        embedding.space,
        len(cache),
    )


def examples_from_scores(rows, inventory, scores, schema="relative-v1"):
    examples = []
    for i, row in enumerate(rows):
        candidates = {}
        for j, concept in enumerate(inventory):
            if concept["concept_id"] in row["candidate_ids"]:
                values = [float(model[i, j]) for model in scores]
                candidates[concept["concept_id"]] = dict(
                    {"lexical": 1.0, "score": float(np.mean(values))},
                    **{"view:" + str(k): value for k, value in enumerate(values)},
                )
        candidates[UNKNOWN] = {"unknown": 1.0}
        if schema == "relative-v1":
            candidates = relative_features(candidates)
        examples.append(
            {
                "id": row["id"],
                "expression": row["expression"],
                "target": row["target"],
                "candidates": candidates,
            }
        )
    return examples


def predict(example, calibrator):
    memory = WorkingMemory(unknown_prior=calibrator.unknown_prior)
    memory.replace_evidence(
        Evidence(
            "prediction",
            "mention",
            "contextual",
            calibrator.likelihoods(example["candidates"]),
            0.5,
            "context",
            calibrator.calibration_id,
            ["context"],
        ),
        example["candidates"],
    )
    return {h.candidate_concept_id: h.probability for h in memory.hypotheses["mention"]}


def fit_on_calibration(examples, schema, training_ids, legacy=False):
    features = (
        RELATIVE_FEATURES
        if schema == "relative-v1"
        else ["lexical", "score", "unknown"]
    )
    if legacy:
        return fit_calibrator(examples, features, training_ids, "cycle-2-authored"), {
            "method": "legacy-fixed-gradient",
            "selection": None,
        }
    groups = sorted({row["expression"] for row in examples})
    validation = []
    for regularization in (0.01, 0.1, 1.0):
        fold_losses = []
        for group in groups:
            train = [row for row in examples if row["expression"] != group]
            heldout = [row for row in examples if row["expression"] == group]
            model = fit_regularized_calibrator(
                train,
                features,
                training_ids,
                "cycle-2-authored",
                regularization,
                feature_schema=schema,
            )
            fold_losses.append(
                soft_target_metrics(
                    [predict(row, model) for row in heldout],
                    [r["target"] for r in heldout],
                )["cross_entropy"]
            )
        validation.append(
            {
                "regularization": regularization,
                "fold_cross_entropy": fold_losses,
                "mean": float(np.mean(fold_losses)),
            }
        )
    best = min(validation, key=lambda x: (x["mean"], -x["regularization"]))
    result = fit_regularized_calibrator(
        examples,
        features,
        training_ids,
        "cycle-2-authored",
        best["regularization"],
        feature_schema=schema,
    )
    return result, {
        "method": "leave-one-calibration-expression-out",
        "fold_expressions": groups,
        "scores": validation,
        "selected_regularization": best["regularization"],
    }


def prediction_report(rows, predictions):
    hard = [i for i, row in enumerate(rows) if len(row["target"]) == 1]
    labels = [next(iter(rows[i]["target"])) for i in hard]
    hard_predictions = [predictions[i] for i in hard]
    per_stage = {}
    for stage in dict.fromkeys(row["stage"] for row in rows):
        indices = [i for i, row in enumerate(rows) if row["stage"] == stage]
        subset = [predictions[i] for i in indices]
        targets = [rows[i]["target"] for i in indices]
        per_stage[stage] = soft_target_metrics(subset, targets)
        per_stage[stage]["mean_entropy"] = float(
            np.mean(
                [
                    -sum(p * np.log(max(p, 1e-12)) for p in row.values())
                    for row in subset
                ]
            )
        )
        per_stage[stage]["mean_unknown_probability"] = float(
            np.mean([row[UNKNOWN] for row in subset])
        )
        per_stage[stage]["known_commitment_rate_at_0.8"] = float(
            np.mean(
                [
                    max(p for c, p in row.items() if c != UNKNOWN) >= 0.8
                    for row in subset
                ]
            )
        )
        if len(targets[0]) == 1:
            per_stage[stage]["classification"] = classification_metrics(
                subset, [next(iter(t)) for t in targets]
            )
    by_id = {row["id"]: p for row, p in zip(rows, predictions)}
    changes, repeat_drift, correction = [], [], []
    for row, prediction in zip(rows, predictions):
        sequence = row["sequence_id"]
        if row["stage"] == "repeat":
            before = by_id[sequence + ":additional_clue"]
            repeat_drift.append(max(abs(prediction[c] - before[c]) for c in prediction))
        if row["stage"] == "additional_clue":
            concept = next(iter(row["target"]))
            changes.append(
                prediction[concept] - by_id[sequence + ":first_clue"][concept]
            )
        if row["stage"] == "correction":
            correct = next(iter(row["target"]))
            before = by_id[sequence + ":additional_clue"]
            correction.append(prediction[correct] - before[correct])
    unknown_predictions = [
        sorted(p, key=lambda c: (-p[c], c))[0] == UNKNOWN for p in hard_predictions
    ]
    positives = sum(unknown_predictions)
    return {
        "soft_targets": soft_target_metrics(predictions, [r["target"] for r in rows]),
        "hard_targets": classification_metrics(hard_predictions, labels),
        "unknown_precision": sum(
            flag and label == UNKNOWN
            for flag, label in zip(unknown_predictions, labels)
        )
        / positives
        if positives
        else None,
        "selective_risk": selective_risk(hard_predictions, labels),
        "per_stage": per_stage,
        "additional_clue_mean_probability_change": float(np.mean(changes)),
        "correction_mean_probability_change": float(np.mean(correction)),
        "maximum_replay_probability_drift": max(repeat_drift, default=0.0),
    }


def replay_in_memory(rows, examples, model):
    memories, results = {}, []
    for row, example in zip(rows, examples):
        sequence = row["sequence_id"] + (
            ":contrast-branch" if row["stage"] == "negated_contrast" else ""
        )
        memory = memories.setdefault(
            sequence, WorkingMemory(unknown_prior=model.unknown_prior)
        )
        context, _ = build_context(row)
        likelihoods = model.likelihoods(example["candidates"])
        evidence = Evidence(
            "evidence:"
            + digest([sequence, context.context_id, model.calibration_id, likelihoods]),
            "mention",
            "contextual-snapshot",
            likelihoods,
            0.5,
            sequence,
            model.calibration_id,
            context.provenance["observation_ids"],
            {"context_id": context.context_id},
        )
        memory.replace_evidence(evidence, example["candidates"])
        # Exercise checkpoint serialization at every stage rather than only testing the final row.
        memories[sequence] = WorkingMemory.restore(
            json.loads(json.dumps(memory.snapshot()))
        )
        results.append(
            {
                h.candidate_concept_id: h.probability
                for h in memory.hypotheses["mention"]
            }
        )
    return results, {
        "sequences": len(memories),
        "maximum_evidence_confidence": max(
            h.evidence_confidence
            for m in memories.values()
            for v in m.hypotheses.values()
            for h in v
        ),
        "maximum_active_snapshots_per_sequence": max(
            sum(e.active for e in m.evidence.values()) for m in memories.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Cycle 2 contextual evidence and alignment research"
    )
    parser.add_argument("--output", default=".semantic/cycle-2")
    parser.add_argument("--training-cache", default=".semantic/benchmark")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, inventory = build_progressive_corpus()
    train_rows, train_inventory = build_corpus()
    assert not {r["expression"].casefold() for r in rows} & {
        r["expression"].casefold() for r in train_rows
    }
    assert not {r["expression"] for r in rows if r["split"] == "calibration"} & {
        r["expression"] for r in rows if r["split"] == "evaluation"
    }
    (output / "corpus.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    model_specs = json.loads(Path(__file__).with_name("models.json").read_text())
    train_arrays, arrays, raw_arrays, prototype_arrays, spaces, timings = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for index, spec in enumerate(model_specs):
        print("Encoding progressive contexts: " + spec["model_id"], flush=True)
        cache, metadata = output / f"model-{index}.npz", output / f"model-{index}.json"
        key = digest(["cycle2-context-v2", rows, inventory, spec])
        encoder = TransformerEncoder(**spec, local_files_only=not args.allow_downloads)
        if (
            cache.exists()
            and metadata.exists()
            and json.loads(metadata.read_text())["cache_key"] == key
        ):
            with np.load(cache, allow_pickle=False) as data:
                vectors, raw, prototypes = (
                    data["vectors"],
                    data["raw_vectors"],
                    data["prototypes"],
                )
            meta = json.loads(metadata.read_text())
            space, timing = SemanticSpace(**meta["space"]), meta["timing"]
        else:
            started = time.monotonic()
            vectors, raw, prototypes, space, contexts = encode_progressive(
                encoder, rows, inventory
            )
            timing = {
                "seconds": time.monotonic() - started,
                "unique_contexts": contexts,
                "native_forward_passes": encoder.forward_passes,
            }
            np.savez_compressed(
                cache, vectors=vectors, raw_vectors=raw, prototypes=prototypes
            )
            metadata.write_text(
                json.dumps(
                    {"cache_key": key, "space": record(space), "timing": timing},
                    indent=2,
                )
            )
        old_npz, old_meta = (
            Path(args.training_cache) / f"model-{index}.npz",
            Path(args.training_cache) / f"model-{index}.json",
        )
        if (
            old_npz.exists()
            and old_meta.exists()
            and json.loads(old_meta.read_text())["cache_key"]
            == digest([train_rows, train_inventory, spec])
        ):
            with np.load(old_npz, allow_pickle=False) as data:
                training = data["vectors"]
        else:
            training, _, _, _ = encode_rows(encoder, train_rows, train_inventory)
        train_arrays.append(training)
        arrays.append(vectors)
        raw_arrays.append(raw)
        prototype_arrays.append(prototypes)
        spaces.append(space)
        timings.append(timing)
        del encoder
    calibration_indices = [
        i for i, row in enumerate(rows) if row["split"] == "calibration"
    ]
    eval_indices = [i for i, row in enumerate(rows) if row["split"] == "evaluation"]
    eval_rows = [rows[i] for i in eval_indices]
    clean_indices = [
        i
        for i in eval_indices
        if rows[i]["stage"] in {"additional_clue", "withheld_sense"}
    ]
    clean_labels = [
        next(iter(rows[i]["target"]))
        if UNKNOWN not in rows[i]["target"]
        else rows[i]["expression"] + ":withheld"
        for i in clean_indices
    ]
    clean_expressions = [rows[i]["expression"] for i in clean_indices]
    registry = TransformationRegistry(output / "transformations")
    training_hash = digest(train_rows)
    all_maps, all_projections, projected_arrays = {}, {}, {}
    quality, controls, cycles = {}, {}, {}
    scores = {
        "native_single": [normalize(arrays[0]) @ normalize(prototype_arrays[0]).T],
        "native_fusion": [
            normalize(x) @ normalize(p).T for x, p in zip(arrays, prototype_arrays)
        ],
    }
    raw_scores = {
        "native_fusion": [
            normalize(x) @ normalize(p).T for x, p in zip(raw_arrays, prototype_arrays)
        ]
    }
    for dimension in (8, 16, 24):
        print(f"Alignment diagnostics at dimension {dimension}", flush=True)
        projections = [
            fit_pca(x, s.space_id, dimension, training_hash)
            for x, s in zip(train_arrays, spaces)
        ]
        trained = [
            p.apply(x, s.space_id) for p, x, s in zip(projections, train_arrays, spaces)
        ]
        projected = [
            p.apply(x, s.space_id) for p, x, s in zip(projections, arrays, spaces)
        ]
        prototypes = [
            p.apply(x, s.space_id)
            for p, x, s in zip(projections, prototype_arrays, spaces)
        ]
        for p in projections:
            registry.register(p)
        maps = {}
        quality[str(dimension)] = {}
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                key = f"{i}->{j}"
                transform = fit_alignment(
                    trained[i],
                    trained[j],
                    projections[i].target_space_id,
                    projections[j].target_space_id,
                    training_hash,
                    centered=True,
                )
                registry.register(transform)
                maps[i, j] = transform
                quality[str(dimension)][key] = alignment_quality(
                    transform.apply(
                        projected[i][clean_indices], projections[i].target_space_id
                    ),
                    projected[j][clean_indices],
                    clean_labels,
                    clean_expressions,
                )
                if dimension == 16:
                    controls[key] = []
                    for seed in (0, 1, 2):
                        rng = np.random.default_rng(seed)
                        shuffled = fit_alignment(
                            trained[i],
                            trained[j][rng.permutation(len(trained[j]))],
                            projections[i].target_space_id,
                            projections[j].target_space_id,
                            digest([training_hash, "shuffled", seed]),
                            centered=True,
                        )
                        random, _ = np.linalg.qr(
                            rng.normal(size=(dimension, dimension))
                        )
                        for name, prediction in (
                            (
                                "shuffled_pairs",
                                shuffled.apply(
                                    projected[i][clean_indices],
                                    projections[i].target_space_id,
                                ),
                            ),
                            ("random_orthogonal", projected[i][clean_indices] @ random),
                        ):
                            controls[key].append(
                                {
                                    "control": name,
                                    "seed": seed,
                                    "metrics": alignment_quality(
                                        prediction,
                                        projected[j][clean_indices],
                                        clean_labels,
                                        clean_expressions,
                                    ),
                                }
                            )
        all_maps[dimension], all_projections[dimension], projected_arrays[dimension] = (
            maps,
            projections,
            projected,
        )
        scores[f"pca_fusion_{dimension}"] = [
            normalize(x) @ normalize(p).T for x, p in zip(projected, prototypes)
        ]
        scores[f"aligned_fusion_{dimension}"] = [
            normalize(projected[0]) @ normalize(prototypes[0]).T
        ] + [
            normalize(maps[i, 0].apply(projected[i], projections[i].target_space_id))
            @ normalize(prototypes[0]).T
            for i in (1, 2)
        ]
        if dimension == 16:
            raw_projected = [
                p.apply(x, s.space_id)
                for p, x, s in zip(projections, raw_arrays, spaces)
            ]
            raw_scores["aligned_fusion_16"] = [
                normalize(raw_projected[0]) @ normalize(prototypes[0]).T
            ] + [
                normalize(
                    maps[i, 0].apply(raw_projected[i], projections[i].target_space_id)
                )
                @ normalize(prototypes[0]).T
                for i in (1, 2)
            ]
            ridge = [
                fit_alignment(
                    trained[i],
                    trained[0],
                    projections[i].target_space_id,
                    projections[0].target_space_id,
                    training_hash,
                    centered=True,
                    ridge=0.1,
                )
                for i in (1, 2)
            ]
            scores["ridge_fusion_16"] = [
                normalize(projected[0]) @ normalize(prototypes[0]).T
            ] + [
                normalize(m.apply(projected[i], projections[i].target_space_id))
                @ normalize(prototypes[0]).T
                for i, m in zip((1, 2), ridge)
            ]
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            cycles[f"{dimension}:{a}->{b}->{c}->{a}"] = evaluate_transitivity(
                maps[a, b],
                maps[b, c],
                maps[a, c],
                maps[c, a],
                projected[a][clean_indices],
                projected[b][clean_indices],
                projected[c][clean_indices],
            )
    results, prediction_tables, models = {}, {}, {}
    plans = [(name, "relative-v1", False) for name in scores] + [
        ("native_fusion", "legacy-v1", True),
        ("native_fusion", "legacy-v1", False),
    ]
    for name, schema, legacy in plans:
        label = name + (
            "_legacy"
            if legacy
            else "_standardized_score"
            if schema == "legacy-v1"
            else ""
        )
        print("Calibrating: " + label, flush=True)
        examples = examples_from_scores(rows, inventory, scores[name], schema)
        model, selection = fit_on_calibration(
            [examples[i] for i in calibration_indices],
            schema,
            [r["id"] for r in train_rows],
            legacy,
        )
        model.required_space_ids = (
            [s.space_id for s in spaces]
            if name != "native_single"
            else [spaces[0].space_id]
        )
        model.candidate_policy = "alias-gated-v1"
        if model.version == 2 and "aligned" in name:
            dimension = int(name.rsplit("_", 1)[1])
            model.required_transformation_ids = [
                all_maps[dimension][i, 0].transformation_id for i in (1, 2)
            ] + [p.transformation_id for p in all_projections[dimension]]
        (output / (label + "-calibration.json")).write_text(
            json.dumps(record(model), indent=2) + "\n"
        )
        predictions = [predict(examples[i], model) for i in eval_indices]
        results[label] = dict(
            prediction_report(eval_rows, predictions),
            selection=selection,
            fit=model.fit_metadata,
        )
        prediction_tables[label], models[label] = predictions, model
        if name in raw_scores and schema == "relative-v1":
            raw_examples = examples_from_scores(rows, inventory, raw_scores[name])
            raw_predictions = [predict(raw_examples[i], model) for i in eval_indices]
            results[label]["raw_repeat_ablation"] = prediction_report(
                eval_rows, raw_predictions
            )
        if name in {"native_fusion", "aligned_fusion_16"} and schema == "relative-v1":
            memory_predictions, diagnostics = replay_in_memory(
                eval_rows, [examples[i] for i in eval_indices], model
            )
            results[label]["working_memory"] = dict(
                prediction_report(eval_rows, memory_predictions), **diagnostics
            )
            assert all(
                np.allclose(list(a.values()), list(b.values()))
                for a, b in zip(predictions, memory_predictions)
            )
    comparisons = {}
    losses = {
        name: [
            -sum(v * np.log(max(p.get(c, 0), 1e-12)) for c, v in row["target"].items())
            for row, p in zip(eval_rows, predictions)
        ]
        for name, predictions in prediction_tables.items()
    }
    for a, b in (
        ("native_fusion", "native_fusion_legacy"),
        ("native_fusion_standardized_score", "native_fusion_legacy"),
        ("aligned_fusion_16", "native_fusion"),
        ("aligned_fusion_16", "pca_fusion_16"),
    ):
        comparisons[a + " minus " + b] = paired_group_interval(
            losses[a], losses[b], [row["expression"] for row in eval_rows]
        )
    report = {
        "cycle": 2,
        "protocol": "docs/semantic-perception/cycle-2-protocol.md",
        "dataset_hash": digest(rows),
        "alignment_training_hash": training_hash,
        "counts": {
            "alignment_training_contexts": len(train_rows),
            "calibration_rows": len(calibration_indices),
            "evaluation_rows": len(eval_indices),
            "calibration_expressions": 4,
            "evaluation_expressions": 8,
            "alignment_evaluation_pairs": len(clean_indices),
        },
        "models": model_specs,
        "spaces": [record(s) for s in spaces],
        "timings": timings,
        "calibrated_disambiguation": results,
        "paired_cross_entropy_comparisons": comparisons,
        "alignment_quality": quality,
        "alignment_controls": controls,
        "transitivity": cycles,
        "projection_training_metrics": {
            str(d): [p.validation_metrics for p in ps]
            for d, ps in all_projections.items()
        },
        "projection_heldout_metrics": {
            str(d): [
                {
                    "retained_centered_energy": float(
                        np.sum(p.apply(x[clean_indices], s.space_id) ** 2)
                        / max(
                            np.sum((x[clean_indices] - np.array(p.source_center)) ** 2),
                            1e-12,
                        )
                    ),
                    "reconstruction_rmse": float(
                        np.sqrt(
                            np.mean(
                                (
                                    (x[clean_indices] - np.array(p.source_center))
                                    - p.apply(x[clean_indices], s.space_id)
                                    @ np.array(p.transformation_matrix).T
                                )
                                ** 2
                            )
                        )
                    ),
                }
                for p, x, s in zip(ps, arrays, spaces)
            ]
            for d, ps in all_projections.items()
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": args.threads,
        },
        "limitations": [
            "Authored English diagnostic corpus with shared scaffolding, not natural conversations",
            "Only eight evaluation expressions; expression bootstrap does not imply domain generalization",
            "Soft labels encode unresolved known alternatives, not empirically observed frequencies",
            "Explicit replay provenance is supplied; paraphrase/syndication detection is not implemented",
            "Fixed supplied concept inventory; no discovery or ontology expansion",
            "Pipeline replay measures context snapshot replacement, not independent evidence multiplication",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "predictions.json").write_text(
        json.dumps({"rows": eval_rows, "predictions": prediction_tables}, indent=2)
        + "\n"
    )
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
                        "domain": "cycle-2-authored",
                    }
                    for i, space in enumerate(spaces)
                ],
            )
        )
    (output / "runtime-concepts.json").write_text(
        json.dumps(runtime_inventory, indent=2) + "\n"
    )
    # Explicit experiment configuration, never automatically activated in Iter.
    (output / "runtime.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "database": "runtime.sqlite3",
                "concepts": "runtime-concepts.json",
                "calibration": "native_fusion_standardized_score-calibration.json",
                "calibration_confidence": 0.5,
                "encoders": [
                    dict(spec, kind="transformer", local_files_only=True)
                    for spec in model_specs
                ],
                "budget_seconds": 60,
                "max_operations": 4,
                "max_spans": 16,
                "context_chars": 3000,
                "context_messages": 8,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "counts": report["counts"],
                "cross_entropy": {
                    name: item["soft_targets"]["cross_entropy"]
                    for name, item in results.items()
                },
                "paired_intervals": comparisons,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
