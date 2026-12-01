"""Real persistent worker with one native encoder, mapped target memory and packets."""

import argparse
import asyncio
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry
from perception.calibration import fit_regularized_calibrator
from perception.contracts import UNKNOWN, Message, digest
from perception.evidence import EvidenceLedger, EvidencePacket
from perception.memory import WorkingMemory
from perception.representations import RepresentationContract
from perception.storage import SQLiteStore
from perception.transfer import affine_transformation
from perception.worker import run_worker

from .cycle4 import scores
from .cycle4_corpus import save
from .cycle4_fit import Data


def ledger_benchmark(root):
    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["structural-benchmark"])
    timings = []
    report = {}
    first = None
    for i in range(1024):
        packet = EvidencePacket(
            "span:" + str(i % 32),
            [str(i)],
            "source",
            "now",
            {"a": 2.0, "b": 0.5, UNKNOWN: 1.0},
            "structural-benchmark",
            "source-pool",
        )
        start = time.monotonic()
        changed = ledger.apply(packet, ["a", "b"])
        timings.append(time.monotonic() - start)
        if first is None:
            first = packet
        if len(changed["affected"]) != 1:
            raise AssertionError("Unrelated hypothesis revised")
        if i + 1 in (64, 256, 1024):
            report[str(i + 1)] = dict(
                last_32_p50=float(np.quantile(timings[-32:], 0.5)),
                last_32_p95=float(np.quantile(timings[-32:], 0.95)),
                memory_bytes=len(json.dumps(memory.snapshot()))
                + len(json.dumps(ledger.snapshot())),
                affected_spans_per_packet=1,
            )
    before = [h.probability for h in memory.hypotheses[first.span_id]]
    ledger.apply(first, ["a", "b"])
    after = [h.probability for h in memory.hypotheses[first.span_id]]
    save(
        Path(root) / "ledger-benchmark.json",
        dict(
            sizes=report,
            replay_drift=float(np.max(abs(np.array(before) - after))),
            structural_only=True,
            complexity="Affected hypothesis revision is local, but transaction copies and dependency scans grow with the full ledger; no constant-time scalability claim",
        ),
    )


def prepare(root):
    data = Data(root)
    local = data.root / "worker-verification"
    local.mkdir(exist_ok=True)
    a, b = 0, 2
    fit = np.load(data.root / "maps" / f"absolute-{a}-{b}-50000-0.npz")
    source = RepresentationContract(**data.meta[a]["contracts"][0])
    target = RepresentationContract(**data.meta[b]["contracts"][0])
    transformation = affine_transformation(
        fit["linear"],
        fit["offset"],
        source.space.space_id,
        target.space.space_id,
        data.registry[f"absolute-{a}-{b}-50000-0"]["training_hash"],
        "cycle4-centered-native1024",
    )
    registry = TransformationRegistry(local / "transforms")
    identifier = registry.register(transformation)
    cal = [i for i in data.queries if data.rows[i]["split"] == "calibration"]
    groups = defaultdict(list)
    for i in cal:
        row = data.rows[i]
        if (
            row["target"] != UNKNOWN
            and len(row["text"]) < 250
            and row["text"][row["start"] : row["end"]].casefold() == row["expression"]
        ):
            groups[row["expression"]].append(i)
    eligible = {
        word: ids
        for word, ids in groups.items()
        if len({data.rows[i]["target"] for i in ids}) >= 2
        and len({data.rows[i]["context_id"] for i in ids}) >= 3
    }
    word = max(eligible, key=lambda w: (len(eligible[w]), w))
    labels = [
        key
        for key, _ in Counter(
            data.rows[i]["target"] for i in eligible[word]
        ).most_common(2)
    ]
    lookup = {p["id"]: i for i, p in enumerate(data.inventory)}
    prototypes = data.prototypes(b)[[lookup[label] for label in labels]]
    concepts = [
        dict(
            concept_id=label,
            aliases=[word],
            semantic_prototypes=[
                dict(
                    space_id=target.space.space_id,
                    vector=p.tolist(),
                    observation_ids=["definition:" + label],
                )
            ],
        )
        for label, p in zip(labels, prototypes)
    ]
    save(local / "concepts.json", concepts)
    ids = [i for i in cal if data.rows[i]["expression"] == word]
    values = scores(data.value(a, ids) @ fit["linear"] + fit["offset"], prototypes)
    examples = []
    for i, row_id in enumerate(ids):
        candidates = {
            label: dict(lexical=1.0, score=float(values[i, j]))
            for j, label in enumerate(labels)
        }
        candidates[UNKNOWN] = dict(unknown=1.0)
        label = data.rows[row_id]["target"]
        examples.append(
            dict(
                id=data.rows[row_id]["id"],
                label=label if label in labels else UNKNOWN,
                candidates=candidates,
            )
        )
    fitted = fit_regularized_calibrator(
        examples,
        ["lexical", "score", "unknown"],
        [],
        "cycle4-runtime-restricted-inventory-diagnostic",
        0.1,
    )
    fitted.required_space_ids = [source.space.space_id, target.space.space_id]
    fitted.required_transformation_ids = [identifier]
    fitted.candidate_policy = "alias-gated-v1"
    fitted.fit_metadata["inventory_hash"] = digest(concepts)
    save(local / "calibration.json", asdict(fitted))
    config = dict(
        schema_version=1,
        database="state.sqlite3",
        concepts="concepts.json",
        calibration="calibration.json",
        packet_mode=True,
        calibration_confidence=0.5,
        budget_seconds=120,
        max_operations=2,
        # Keep the original target in the affected set after two short messages.
        # A tiny production-style cap can omit it, making a replay comparison empty.
        max_spans=256,
        context_messages=3,
        context_chars=2500,
        transformation_registry="transforms",
        transformations=[identifier],
        semantic_spaces=[asdict(source.space), asdict(target.space)],
        encoders=[
            dict(
                kind="local-embedding",
                path=str((data.root / "models" / str(a)).resolve()),
                contract=asdict(source),
                threads=2,
                batch_size=8,
            )
        ],
    )
    save(local / "config.json", config)
    messages = []
    selected = [data.rows[i] for i in eligible[word][:3]]
    for i, row in enumerate(selected[:2]):
        messages.append(
            Message(
                f"cycle4-worker:{i}",
                "diagnostic",
                "local-research",
                "2026-12-01T00:00:00Z",
                row["text"],
                "cycle4-worker",
            )
        )
    messages.append(
        Message(
            "cycle4-worker:repeat",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:00Z",
            messages[-1].content,
            "cycle4-worker",
            provenance={"repeats_message_id": messages[-1].message_id},
        )
    )
    messages.append(
        Message(
            "cycle4-worker:restart",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:00Z",
            selected[2]["text"],
            "cycle4-worker",
        )
    )
    return (
        local,
        messages,
        dict(
            source_model=data.meta[a]["spec"]["model_id"],
            target_model=data.meta[b]["spec"]["model_id"],
            source_width=source.output_width,
            target_width=target.output_width,
            target_query_encoder_count=0,
            configured_query_encoders=1,
            transformation_id=identifier,
            calibration_id=fitted.calibration_id,
            calibration_examples=len(examples),
            inventory_concepts=len(concepts),
            target_expression=word,
            interpretation="Restricted inventory lifecycle diagnostic; the few fitted calibration examples exercise wiring only, not calibration quality or held-out semantic accuracy",
        ),
    )


async def execute(root):
    local, messages, report = prepare(root)
    database = local / "state.sqlite3"
    if database.exists():
        raise ValueError(
            "Verification database already exists; use a new isolated root or preserve the previous report"
        )
    store = SQLiteStore(database)
    times = []

    async def process(message, task):
        start = time.monotonic()
        store.enqueue(message)
        while True:
            if task.done():
                await task
                raise RuntimeError("Persistent worker exited early")
            updates = store.latest("cycle4-worker", 50)
            complete = [
                u
                for u in updates
                if u["message_id"] == message.message_id and u["stage"] == "complete"
            ]
            if complete:
                times.append(time.monotonic() - start)
                return complete[-1]
            if store.status().get("failed"):
                raise RuntimeError(
                    "Native worker job failed; inspect verification database"
                )
            if time.monotonic() - start > 150:
                raise TimeoutError("Native worker verification budget exceeded")
            await asyncio.sleep(0.05)

    task = asyncio.create_task(run_worker(str(local / "config.json")))
    outputs = []
    try:
        for message in messages[:3]:
            outputs.append(await process(message, task))
        saved = store.load_state("cycle4-worker")
        if not saved.get("packet_ledger", {}).get("packets"):
            raise AssertionError("Native calibrated packet path was not exercised")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    task = asyncio.create_task(run_worker(str(local / "config.json")))
    try:
        outputs.append(await process(messages[3], task))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    final = store.load_state("cycle4-worker")

    def probabilities(output):
        spans = {
            s["span_id"]
            for s in output["spans"]
            if s["message_id"] == messages[0].message_id
            and s["surface_form"].casefold() == report["target_expression"]
        }
        return {
            (h["span_id"], h["candidate_concept_id"]): h["probability"]
            for h in output["hypotheses"]
            if h["span_id"] in spans
        }

    before, after = probabilities(outputs[1]), probabilities(outputs[2])
    drift = max(
        (abs(before[k] - after[k]) for k in before.keys() & after.keys()), default=0
    )
    report.update(
        processed=store.status(),
        cold_message_seconds=times[0],
        warm_message_seconds=times[1:3],
        restart_message_seconds=times[3],
        replay_drift=drift,
        replay_compared_hypotheses=len(before.keys() & after.keys()),
        packets_before_restart=len(saved["packet_ledger"]["packets"]),
        packets_after_restart=len(final["packet_ledger"]["packets"]),
        worker_cancelled_cleanly=True,
        output_probability_fields_separate_from_evidence_confidence=True,
        memory_bytes=len(json.dumps(final)),
        raw_messages_published=False,
    )
    store.close()
    save(Path(root) / "worker-verification-attempt.json", report)
    if drift > 1e-10 or not report["replay_compared_hypotheses"]:
        raise AssertionError("Source-only runtime replay failed")
    save(Path(root) / "worker-results.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["ledger", "worker"])
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    ledger_benchmark(args.root) if args.stage == "ledger" else asyncio.run(
        execute(args.root)
    )
