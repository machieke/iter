"""Bounded preprocessing, extraction and historical memory diagnostics.

These do not select the primary configuration. Progressive fixtures are authored
regression data, not independent evidence about natural-language generalization.
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry, normalize
from perception.context import ConservativeExtractor
from perception.contracts import Evidence, Message, digest
from perception.memory import WorkingMemory

from .cycle3 import PAIRS, save
from .cycle3_extract import VIEWS, load_rows, span_indices
from .cycle3_metrics import rank_summary
from .progressive_corpus import build_progressive_corpus
from .research_cycle import (
    build_context,
    examples_from_scores,
    fit_on_calibration,
    prediction_report,
    replay_in_memory,
)


def encode_items(root, spec, view, items, preprocessing):
    """One query encoder only. Definitions and query inputs share a declared space."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    key = digest([spec, view, items, preprocessing, "cycle3-diagnostic-v1"])
    cache = Path(root) / "diagnostic-cache" / key
    cache.parent.mkdir(exist_ok=True)
    if cache.with_suffix(".npz").exists():
        with np.load(cache.with_suffix(".npz"), allow_pickle=False) as data:
            values = data["vectors"]
        return values, json.loads(cache.with_suffix(".json").read_text())
    tok = AutoTokenizer.from_pretrained(
        spec["local_path"],
        local_files_only=True,
        use_fast=True,
        trust_remote_code=False,
    )
    model = AutoModel.from_pretrained(
        spec["local_path"],
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    layer, pool = VIEWS[view]
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault((item["text"], item["start"], item["end"]), []).append(i)
    keys = list(groups)
    values = np.empty((len(items), 768), dtype=np.float32)
    started = time.monotonic()
    for offset in range(0, len(keys), 8):
        batch = keys[offset : offset + 8]
        tokens = tok(
            [x[0] for x in batch],
            return_tensors="pt",
            return_offsets_mapping=True,
            padding=True,
            truncation=False,
        )
        if tokens["input_ids"].shape[1] > 512:
            raise ValueError("Diagnostic exceeds encoder budget")
        offsets = tokens.pop("offset_mapping").tolist()
        with torch.inference_mode():
            out = (
                model(**tokens, output_hidden_states=True)
                .hidden_states[layer]
                .cpu()
                .float()
                .numpy()
            )
        for b, key_item in enumerate(batch):
            text, start, end = key_item
            indices = span_indices(offsets[b], start, end, text)
            vector = out[b, indices].mean(0) if pool == "mean" else out[b, indices[0]]
            values[groups[key_item]] = vector
    meta = {
        "cache_key": key,
        "seconds": time.monotonic() - started,
        "contexts": len(keys),
        "examples": len(items),
        "model": spec["model_id"],
        "view": view,
        "preprocessing": preprocessing,
    }
    np.savez(cache.with_suffix(".npz"), vectors=values)
    save(cache.with_suffix(".json"), meta)
    return values, meta


def preprocess(item, mode):
    text, start, end = item["text"], item["start"], item["end"]
    if mode == "isolated":
        return {"text": text[start:end], "start": 0, "end": end - start}
    prefix = "<target>"
    return {
        "text": text[:start] + prefix + text[start:end] + "</target>" + text[end:],
        "start": start + len(prefix),
        "end": end + len(prefix),
    }


def incremental_packets(rows):
    """Gold coreference supplies the conditioning alias, never a sense label."""
    packets = []
    for row in rows:
        message = row["messages"][-1]
        observation = message.get("provenance", {}).get(
            "repeats_message_id", message["message_id"]
        )
        alias = row["expression"]
        packets.append(
            {
                "text": alias + ": " + message["content"],
                "start": 0,
                "end": len(alias),
                "observation_id": observation,
                "target_message_id": row["target_message_id"],
                "relation": "describes",
                "coreference": "gold-author-annotation",
                "conditioning_alias_is_evidence": False,
                "retract_previous": row["stage"] == "correction",
            }
        )
    return packets


def incremental_predictions(rows, examples, calibrator, packets):
    memories = {}
    predictions = []
    for row, example, packet in zip(rows, examples, packets):
        key = row["sequence_id"] + (
            ":contrast" if row["stage"] == "negated_contrast" else ""
        )
        if key not in memories:
            memories[key] = WorkingMemory(unknown_prior=calibrator.unknown_prior)
            memories[key].activate("mention", example["candidates"])
        memory = memories[key]
        if row["stage"] not in {"ambiguous", "repeat"}:
            evidence = Evidence(
                "clue:"
                + digest([key, packet["observation_id"], calibrator.calibration_id]),
                "mention",
                "independent-clue",
                calibrator.likelihoods(example["candidates"]),
                0.5,
                packet["observation_id"],
                calibrator.calibration_id,
                [packet["observation_id"]],
                {
                    "relation": packet["relation"],
                    "coreference_target": packet["target_message_id"],
                    "conditional_independence_assumed": True,
                    "conditioning_alias_is_evidence": False,
                },
            )
            if packet["retract_previous"]:
                memory.replace_evidence(
                    evidence,
                    example["candidates"],
                    retract_ids=[k for k, e in memory.evidence.items() if e.active],
                )
            else:
                memory.add_evidence(evidence)
        memory = WorkingMemory.restore(memory.snapshot())
        memories[key] = memory
        predictions.append(
            {
                h.candidate_concept_id: h.probability
                for h in memory.hypotheses["mention"]
            }
        )
    return predictions


def run(root):
    root = Path(root)
    rows, inventory = load_rows(root)
    lock = json.loads((root / "selection-lock.json").read_text())
    specs = json.loads((root / "model-lock.json").read_text())
    primary = json.loads((root / "report-base.json").read_text())
    meta = [json.loads((root / f"model-{i}.json").read_text()) for i in range(3)]
    arrays = [np.load(m["array"], mmap_mode="r") for m in meta]
    final = [(i, r) for i, r in enumerate(rows) if r["split"] == "evaluation"]
    subset = sorted(final, key=lambda pair: digest(pair[1]["id"]))[:240]
    subset_rows = [r for _, r in subset]
    result = {
        "preprocessing_controls": {},
        "historical_progressive": {},
        "automatic_extraction": {},
    }
    for model, (spec, view) in enumerate(zip(specs, lock["selected_views"])):
        reference = (
            normalize(arrays[model][view, [i for i, _ in subset], :])
            @ normalize(arrays[model][view, len(rows) :, :]).T
        )
        result["preprocessing_controls"][str(model)] = {
            "full_context": rank_summary(reference, subset_rows, inventory)
        }
        for mode in ("isolated", "marked"):
            items = [preprocess(r, mode) for r in subset_rows + inventory]
            vectors, timing = encode_items(root, spec, view, items, mode)
            scores = (
                normalize(vectors[: len(subset)]) @ normalize(vectors[len(subset) :]).T
            )
            result["preprocessing_controls"][str(model)][mode] = {
                "ungated": rank_summary(scores, subset_rows, inventory),
                "gated": rank_summary(scores, subset_rows, inventory, True),
                "timing": timing,
                "separate_space": True,
                "cross_model_map_applied": False,
            }
        print("Preprocessing controls", model, flush=True)
    # Authentic preceding-sentence context from the same held-out documents.
    predecessors = {}
    with zipfile.ZipFile(root / "sources" / "semcor.zip") as archive:
        for path in archive.namelist():
            if not path.endswith(".xml"):
                continue
            previous = None
            for sentence in ET.fromstring(archive.read(path)).iter("s"):
                text = " ".join(
                    "".join(token.itertext()).replace("_", " ") for token in sentence
                )
                predecessors[Path(path).stem + ":" + sentence.get("snum")] = previous
                previous = text
    extended = []
    extended_rows = []
    excluded = 0
    for row in subset_rows:
        prefix = predecessors.get(row["context_id"])
        if not prefix or len(prefix.split()) > 100:
            excluded += 1
            continue
        extended.append(
            {
                "text": prefix + "\n" + row["text"],
                "start": len(prefix) + 1 + row["start"],
                "end": len(prefix) + 1 + row["end"],
            }
        )
        extended_rows.append(row)
    from transformers import AutoTokenizer

    common = np.ones(len(extended), dtype=bool)
    for spec in specs:
        tokenizer = AutoTokenizer.from_pretrained(
            spec["local_path"],
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        common &= np.array(
            [
                len(ids) <= 512
                for ids in tokenizer([r["text"] for r in extended], truncation=False)[
                    "input_ids"
                ]
            ]
        )
    excluded += int((~common).sum())
    extended = [r for r, k in zip(extended, common) if k]
    extended_rows = [r for r, k in zip(extended_rows, common) if k]
    extended_vectors = []
    for spec, view in zip(specs, lock["selected_views"]):
        values, _ = encode_items(
            root, spec, view, extended, "semcor-spaced-words-preceding-sentence-window"
        )
        extended_vectors.append(values)
    registry = TransformationRegistry(root / "transforms")
    result["authentic_cross_sentence"] = {
        "queries": len(extended_rows),
        "excluded": excluded,
        "methods": {},
    }
    index_by_id = {r["id"]: i for i, r in enumerate(rows)}
    reference_ids = [index_by_id[r["id"]] for r in extended_rows]
    for model, view in enumerate(lock["selected_views"]):
        prototypes = normalize(arrays[model][view, len(rows) :])
        result["authentic_cross_sentence"]["methods"][f"native-{model}"] = {
            "single_sentence": rank_summary(
                normalize(arrays[model][view, reference_ids]) @ prototypes.T,
                extended_rows,
                inventory,
            ),
            "preceding_sentence": rank_summary(
                normalize(extended_vectors[model]) @ prototypes.T,
                extended_rows,
                inventory,
            ),
        }
    for a, b in PAIRS:
        transform = registry.get(primary["transform_ids"][f"{a}->{b}"])
        prototypes = normalize(arrays[b][lock["selected_views"][b], len(rows) :])
        result["authentic_cross_sentence"]["methods"][f"transfer-{a}-{b}"] = {
            "single_sentence": rank_summary(
                normalize(
                    transform.apply(
                        arrays[a][lock["selected_views"][a], reference_ids],
                        transform.source_space_id,
                    )
                )
                @ prototypes.T,
                extended_rows,
                inventory,
            ),
            "preceding_sentence": rank_summary(
                normalize(
                    transform.apply(extended_vectors[a], transform.source_space_id)
                )
                @ prototypes.T,
                extended_rows,
                inventory,
            ),
        }
    aliases = sorted({a for item in inventory for a in item["aliases"]})
    extractor = ConservativeExtractor(aliases)
    matched = 0
    multi_matched = 0
    multi_total = 0
    cache = {}
    for _, row in final:
        if row["context_id"] not in cache:
            message = Message(
                row["context_id"],
                "semcor",
                row["document"],
                "frozen",
                row["text"],
                row["document"],
            )
            spans, _ = extractor.extract(message)
            cache[row["context_id"]] = {(s.start_offset, s.end_offset) for s in spans}
        correct = (row["start"], row["end"]) in cache[row["context_id"]]
        matched += correct
        if " " in row["text"][row["start"] : row["end"]]:
            multi_total += 1
            multi_matched += correct
    result["automatic_extraction"] = {
        "gold_mentions": len(final),
        "exact_span_recall": matched / len(final),
        "multiword_mentions": multi_total,
        "multiword_recall": multi_matched / multi_total if multi_total else None,
        "precision": None,
        "precision_reason": "SemCor annotation is incomplete; unannotated predicted spans are not established false positives",
        "coreference_or_relations_inferred": False,
    }
    progressive, definitions = build_progressive_corpus()
    items = []
    for row in progressive:
        context, span = build_context(row)
        start, end = context.locate(span.message_id, span.start_offset, span.end_offset)
        items.append({"text": context.text, "start": start, "end": end})
    for concept in definitions:
        text = concept["definitions"][0]
        alias = concept["aliases"][0]
        start = text.casefold().index(alias.casefold())
        items.append({"text": text, "start": start, "end": start + len(alias)})
    vectors = []
    timings = []
    for spec, view in zip(specs, lock["selected_views"]):
        values, timing = encode_items(
            root, spec, view, items, "unaltered-progressive-context"
        )
        vectors.append(values)
        timings.append(timing)
    count = len(progressive)
    scores = {}
    for i in range(3):
        scores[f"native-{i}"] = (
            normalize(vectors[i][:count]) @ normalize(vectors[i][count:]).T
        )
    scores["native-fusion"] = np.mean([scores[f"native-{i}"] for i in range(3)], axis=0)
    registry = TransformationRegistry(root / "transforms")
    for a, b in PAIRS:
        transform = registry.get(primary["transform_ids"][f"{a}->{b}"])
        scores[f"transfer-{a}-{b}"] = (
            normalize(transform.apply(vectors[a][:count], transform.source_space_id))
            @ normalize(vectors[b][count:]).T
        )
    for name, values in scores.items():
        examples = examples_from_scores(progressive, definitions, [values], "legacy-v1")
        cal = [e for e, r in zip(examples, progressive) if r["split"] == "calibration"]
        fitted, _ = fit_on_calibration(cal, "legacy-v1", [])
        if name.startswith("transfer"):
            _, a, b = name.split("-")
            fitted.required_transformation_ids = [primary["transform_ids"][f"{a}->{b}"]]
        fitted.fit_metadata["cycle3_identity"] = digest(
            [name, lock["selection_id"], digest(definitions)]
        )
        predictions, wm = replay_in_memory(progressive, examples, fitted)
        evaluation = [
            i for i, r in enumerate(progressive) if r["split"] == "evaluation"
        ]
        report = prediction_report(
            [progressive[i] for i in evaluation], [predictions[i] for i in evaluation]
        )
        drift = []
        for i, row in enumerate(progressive):
            if row["stage"] == "repeat":
                previous = next(
                    j
                    for j, r in enumerate(progressive)
                    if r["sequence_id"] == row["sequence_id"]
                    and r["stage"] == "additional_clue"
                )
                drift.append(
                    max(
                        abs(predictions[i][c] - predictions[previous][c])
                        for c in predictions[i]
                    )
                )
        report["maximum_replay_posterior_drift"] = max(drift)
        report["memory"] = wm
        result["historical_progressive"][name] = report
        print("Historical progressive", name, flush=True)
    result["historical_progressive_timing"] = timings
    packets = incremental_packets(progressive)
    definition_items = items[len(progressive) :]
    incremental_vectors = []
    for spec, view in zip(specs, lock["selected_views"]):
        values, _ = encode_items(
            root,
            spec,
            view,
            packets + definition_items,
            "gold-coreference-conditioned-disjoint-clue",
        )
        incremental_vectors.append(values)
    result["incremental_evidence"] = {}
    # One encoder supplies each packet. Multiple encoders and transformed copies
    # are not treated as independent likelihood observations.
    for model, values in enumerate(incremental_vectors):
        scores = normalize(values[:count]) @ normalize(values[count:]).T
        examples = examples_from_scores(progressive, definitions, [scores], "legacy-v1")
        cal = [
            e
            for e, r in zip(examples, progressive)
            if r["split"] == "calibration" and r["stage"] not in {"ambiguous", "repeat"}
        ]
        fitted, _ = fit_on_calibration(cal, "legacy-v1", [])
        fitted.fit_metadata["cycle3_identity"] = digest(
            [model, lock["selection_id"], "gold-coreference-conditioned-disjoint-clue"]
        )
        predictions = incremental_predictions(progressive, examples, fitted, packets)
        evaluation = [
            i for i, r in enumerate(progressive) if r["split"] == "evaluation"
        ]
        result["incremental_evidence"][str(model)] = prediction_report(
            [progressive[i] for i in evaluation], [predictions[i] for i in evaluation]
        )
        drift = []
        for i, row in enumerate(progressive):
            if row["stage"] == "repeat":
                previous = next(
                    j
                    for j, r in enumerate(progressive)
                    if r["sequence_id"] == row["sequence_id"]
                    and r["stage"] == "additional_clue"
                )
                drift.append(
                    max(
                        abs(predictions[i][c] - predictions[previous][c])
                        for c in predictions[i]
                    )
                )
        result["incremental_evidence"][str(model)]["maximum_replay_posterior_drift"] = (
            max(drift)
        )
    result["incremental_annotation_hash"] = digest(packets)
    save(root / "incremental-annotations.json", packets)
    result["limitations"] = [
        "No fresh progressive labels; these are Cycle 2 regression fixtures.",
        "No parser-derived relation/coreference or actual PeTTa/PLN inference.",
        "Incremental clues use gold coreference and an explicit conditional-independence assumption; this assumption is not established by natural-language evidence.",
        "Native preprocessing controls do not establish transfer across differently preprocessed spaces.",
    ]
    save(root / "diagnostics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    run(parser.parse_args().root)
