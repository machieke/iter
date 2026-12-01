"""Exercise a real single-source encoder, fixed target memory and replay contract."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry
from perception.context import assemble_context, span
from perception.contracts import UNKNOWN, Evidence, Message, SemanticSpace, digest
from perception.encoders import TransformerEncoder
from perception.memory import WorkingMemory
from perception.transfer import TransferMemory, TransformationGraph

from .cycle3 import save
from .cycle3_extract import load_rows
from .cycle3_metrics import paired_interval, probabilities, retrieval_rows


def verify(root):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    root = Path(root)
    rows, inventory = load_rows(root)
    report = json.loads((root / "report.json").read_text())
    lock = json.loads((root / "selection-lock.json").read_text())
    specs = json.loads((root / "model-lock.json").read_text())
    metadata = [json.loads((root / f"model-{i}.json").read_text()) for i in range(3)]
    source, target = 0, 1
    space = SemanticSpace(**metadata[source]["spaces"][lock["selected_views"][source]])
    encoder = TransformerEncoder(
        specs[source]["model_id"],
        specs[source]["revision"],
        layer=space.layer_id,
        pooling=space.pooling_strategy,
        normalization=space.normalization,
        preprocessing=space.preprocessing,
    )
    # Only the source checkpoint is loaded here. The target has no executable
    # encoder in this process; its inventory is a fixed precomputed array.
    encoder.tokenizer = AutoTokenizer.from_pretrained(
        specs[source]["local_path"],
        local_files_only=True,
        use_fast=True,
        trust_remote_code=False,
    )
    encoder.model = AutoModel.from_pretrained(
        specs[source]["local_path"],
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    array = np.load(metadata[target]["array"], mmap_mode="r")
    target_space = SemanticSpace(
        **metadata[target]["spaces"][lock["selected_views"][target]]
    )
    memory = TransferMemory(
        target_space.space_id,
        [r["id"] for r in inventory],
        array[lock["selected_views"][target], len(rows) :],
        digest(inventory),
    )
    registry = TransformationRegistry(root / "transforms")
    transform = registry.get(report["transform_ids"]["0->1"])
    selected = min(
        ((i, r) for i, r in enumerate(rows) if r["split"] == "evaluation"),
        key=lambda pair: digest(pair[1]["id"]),
    )
    i, row = selected
    message = Message(
        "cycle3-source-query",
        "test",
        row["document"],
        "frozen",
        row["text"],
        "verification",
    )
    context = assemble_context(message, [])
    mention = span(message, row["start"], row["end"])
    started = time.monotonic()
    embedding = encoder.encode_spans(context, [mention])[0]
    encoder_seconds = time.monotonic() - started
    before = list(embedding.vector)
    started = time.monotonic()
    answer = memory.query(embedding, transform)
    transfer_seconds = time.monotonic() - started
    if embedding.space.space_id != space.space_id or embedding.vector != before:
        raise AssertionError("Space or source vector changed")
    reference = np.load(metadata[source]["array"], mmap_mode="r")[
        lock["selected_views"][source], i
    ]
    vector_error = float(np.max(abs(np.asarray(embedding.vector) - reference)))
    if vector_error > 1e-4:
        raise AssertionError(
            "Native encoder differs materially from frozen batch extraction"
        )
    if (
        answer["observation_ids"] != [message.message_id]
        or answer["independent_evidence"]
    ):
        raise AssertionError("Lost observation provenance")
    calibration = report["methods"]["transfer-d768-0-1"]["policies"]["ungated"][
        "calibration"
    ]
    score = np.array([[answer["scores"][r["id"]] for r in inventory]])
    posterior = probabilities(
        score, [row], inventory, calibration, calibration["identity"]
    )[0]
    candidates = [r["id"] for r in inventory] + [UNKNOWN]
    wm = WorkingMemory()
    prior = np.r_[np.full(len(inventory), 0.8 / len(inventory)), 0.2]
    evidence = Evidence(
        "source-query",
        "mention",
        "contextual-snapshot",
        dict(zip(candidates, (posterior / prior).tolist())),
        0.5,
        "verification",
        calibration["calibration_id"],
        answer["observation_ids"],
        {
            "source_embedding_id": embedding.embedding_id,
            "transformation_ids": [transform.transformation_id],
        },
    )
    wm.replace_evidence(evidence, candidates)
    first = {h.candidate_concept_id: h.probability for h in wm.hypotheses["mention"]}
    wm = WorkingMemory.restore(wm.snapshot())
    wm.replace_evidence(evidence, candidates)
    second = {h.candidate_concept_id: h.probability for h in wm.hypotheses["mention"]}
    drift = max(abs(first[k] - second[k]) for k in first)
    if drift != 0:
        raise AssertionError("Replay changed posterior")
    graph = TransformationGraph()
    edges = []
    query_rows = [r for r in rows if r["split"] != "train"]
    development = [i for i, r in enumerate(query_rows) if r["split"] == "development"]
    development_rows = [query_rows[i] for i in development]
    for path in report["paths"]:
        a, b = path["source"], path["target"]
        t = registry.get(report["transform_ids"][f"{a}->{b}"])
        scores = np.load(root / "scores" / f"transfer-d768-{a}-{b}.npy", mmap_mode="r")[
            development
        ]
        metrics = retrieval_rows(scores, development_rows, inventory)
        uncertainty = paired_interval(
            metrics["mrr"],
            np.zeros(len(development)),
            [r["document"] for r in development_rows],
        )
        graph.add(
            t,
            "semcor-development",
            path["development_direct_mrr"],
            uncertainty,
            1.0,
        )
        edges.append(
            {
                "source": t.source_space_id,
                "target": t.target_space_id,
                "transform_id": t.transformation_id,
                "validation_domain": "semcor-development",
                "development_mrr": path["development_direct_mrr"],
                "uncertainty": uncertainty,
                "matrix_multiplications": 1,
            }
        )
    for path in report["paths"]:
        a, b, c = path["source"], path["target"], path["middle"]
        ids = [
            SemanticSpace(**metadata[i]["spaces"][lock["selected_views"][i]]).space_id
            for i in (a, b, c)
        ]
        graph.validate_path(
            ids[:2],
            path["development_direct_mrr"],
            "semcor-development",
            lock["development_ids_hash"],
        )
        graph.validate_path(
            [ids[0], ids[2], ids[1]],
            path["development_indirect_mrr"],
            "semcor-development",
            lock["development_ids_hash"],
        )
        selected_path = graph.select(ids[0], ids[1], "semcor-development")
        expected = [
            SemanticSpace(**metadata[i]["spaces"][lock["selected_views"][i]]).space_id
            for i in path["selected_path"]
        ]
        if list(selected_path) != expected:
            raise AssertionError(
                "Graph routing disagrees with locked complete-path selection"
            )
    result = {
        "source_model": specs[source]["model_id"],
        "target_model": specs[target]["model_id"],
        "source_encoder_passes": encoder.forward_passes,
        "target_query_encoder_passes": 0,
        "query_observation_id": row["id"],
        "encoder_seconds": encoder_seconds,
        "map_and_inventory_seconds": transfer_seconds,
        "batch_vs_single_max_vector_error": vector_error,
        "replay_posterior_drift": drift,
        "original_vector_preserved": embedding.vector == before,
        "transform_id": transform.transformation_id,
        "calibration_id": calibration["calibration_id"],
        "graph_id": graph.graph_id,
        "graph_edges": edges,
        "graph_routing_enabled_by_default": False,
        "actual_pln_executed": False,
    }
    save(root / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    verify(parser.parse_args().root)
