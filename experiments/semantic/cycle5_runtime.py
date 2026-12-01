"""Actual channel and persistent worker using an eligible source and fixed target memory."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from perception.alignment import TransformationRegistry
from perception.calibration import fit_regularized_calibrator
from perception.contracts import UNKNOWN, Message, SemanticSpace, digest
from perception.integration import append_context
from perception.storage import SQLiteStore
from perception.transfer import affine_transformation

from . import cycle4_runtime
from .cycle4_corpus import save
from .cycle5_extract import Cache, Data, deadline
from .cycle5_metrics import cosine, labeled


def prepare(root):
    import numpy as np

    data = Data(root)
    local = data.root / "worker-verification"
    local.mkdir(exist_ok=True)
    source, target = 1, 2
    selections = {
        m: json.loads((data.root / f"selection-{m}.json").read_text())
        for m in (source, target)
    }
    caches = {m: Cache(data, m, selections[m]["selected"]) for m in (source, target)}
    source_space = SemanticSpace(**caches[source].identity["space"])
    target_space = SemanticSpace(**caches[target].identity["space"])
    name = "primary-1-2-5000-0"
    fit = np.load(data.root / "maps" / (name + ".npz"))
    registry = json.loads((data.root / "fit-registry.json").read_text())
    transformation = affine_transformation(
        fit["linear"],
        fit["offset"],
        source_space.space_id,
        target_space.space_id,
        registry[name]["identity"]["training_ids_hash"],
        "cycle5-eligible-source-fixed-target-worker",
    )
    transforms = TransformationRegistry(local / "transforms")
    identifier = transforms.register(transformation)
    cal = data.split("calibration")
    rows = labeled([data.rows[i] for i in cal], data.inventory)
    groups = defaultdict(list)
    for i, r in zip(cal, rows):
        if (
            r["target"] != UNKNOWN
            and len(r["text"]) < 220
            and r["text"][r["start"] : r["end"]].casefold() == r["expression"]
        ):
            groups[r["expression"]].append((i, r))
    groups = {
        word: items
        for word, items in groups.items()
        if len({r["target"] for _, r in items}) >= 2
    }
    word = max(groups, key=lambda w: (len(groups[w]), w))
    items = groups[word]
    concepts_ids = [c for c, _ in Counter(r["target"] for _, r in items).most_common(2)]
    lookup = {p["id"]: i for i, p in enumerate(data.inventory)}
    prototypes = caches[target].get([len(data.rows) + lookup[c] for c in concepts_ids])
    concepts = [
        dict(
            concept_id=c,
            aliases=[word],
            semantic_prototypes=[
                dict(
                    space_id=target_space.space_id,
                    vector=p.tolist(),
                    observation_ids=["definition:" + c],
                )
            ],
        )
        for c, p in zip(concepts_ids, prototypes)
    ]
    save(local / "concepts.json", concepts)
    scores = cosine(
        caches[source].get([i for i, _ in items]) @ fit["linear"] + fit["offset"],
        prototypes,
    )
    examples = []
    for k, (_, r) in enumerate(items):
        candidates = {
            c: dict(lexical=1.0, score=float(scores[k, j]))
            for j, c in enumerate(concepts_ids)
        }
        candidates[UNKNOWN] = dict(unknown=1.0)
        examples.append(
            dict(
                id=r["id"],
                label=r["target"] if r["target"] in concepts_ids else UNKNOWN,
                candidates=candidates,
            )
        )
    fitted = fit_regularized_calibrator(
        examples,
        ["lexical", "score", "unknown"],
        [],
        "cycle5-runtime-restricted-inventory-calibration-diagnostic",
        0.1,
    )
    fitted.required_space_ids = [source_space.space_id, target_space.space_id]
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
        ledger_kind="indexed",
        calibration_confidence=0.5,
        budget_seconds=120,
        max_operations=2,
        max_spans=256,
        context_messages=3,
        context_chars=2500,
        transformation_registry="transforms",
        transformations=[identifier],
        semantic_spaces=[asdict(source_space), asdict(target_space)],
        encoders=[
            dict(
                kind="target-readout",
                mode="native",
                backend=dict(
                    path=str(Path(".semantic/cycle-4/models/1").resolve()),
                    contract=caches[source].identity["contract"],
                    threads=1,
                    batch_size=8,
                    early_exit=True,
                    inference_deadline=deadline(root, source),
                    max_tokens=512,
                ),
            )
        ],
    )
    save(local / "config.json", config)
    chosen = [next(r for _, r in items if r["target"] == c) for c in concepts_ids]
    # The existing lifecycle harness uses this conversation key; storage is isolated in Cycle 5.
    messages = [
        Message(
            "cycle5-worker:0",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:00Z",
            chosen[0]["text"],
            "cycle4-worker",
        ),
        Message(
            "cycle5-worker:1",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:01Z",
            "Correction: " + chosen[1]["text"],
            "cycle4-worker",
        ),
    ]
    messages.append(
        Message(
            "cycle5-worker:repeat",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:02Z",
            messages[-1].content,
            "cycle4-worker",
            provenance=dict(repeats_message_id=messages[-1].message_id),
        )
    )
    messages.append(
        Message(
            "cycle5-worker:restart",
            "diagnostic",
            "local-research",
            "2026-12-01T00:00:03Z",
            chosen[0]["text"],
            "cycle4-worker",
        )
    )
    report = dict(
        source_model=source_space.model_id,
        target_model=target_space.model_id,
        source_space=source_space.space_id,
        target_space=target_space.space_id,
        source_width=1024,
        target_width=1024,
        target_query_encoder_count=0,
        configured_query_encoders=1,
        transformation_id=identifier,
        calibration_id=fitted.calibration_id,
        calibration_examples=len(examples),
        inventory_concepts=2,
        target_expression=word,
        ledger_kind="indexed",
        encoder_kind="target-readout/native",
        primary_training_pairs=5000,
        interpretation="Restricted inventory lifecycle fixture, not a held-out semantic quality result",
        hosted_llm_invoked=False,
        pln_in_this_worker=False,
        pln_scope="Actual retained-state PeTTa inference separately verified; worker reasoning bridge not enabled in this arm",
    )
    return local, messages, report


async def execute(root, channel_only=False):
    if not channel_only and time.time() >= deadline(root, 1):
        raise TimeoutError("Primary inference deadline")
    previous = cycle4_runtime.prepare
    cycle4_runtime.prepare = prepare
    try:
        if not channel_only:
            await cycle4_runtime.execute(root)
    finally:
        cycle4_runtime.prepare = previous
    root = Path(root)
    local = root / "worker-verification"
    config = json.loads((local / "config.json").read_text())
    config["database"] = "channel.sqlite3"
    save(local / "channel-config.json", config)
    (local / "channels").mkdir(exist_ok=True)
    fixture = local / "channels" / "channel_fixture.py"
    fixture.write_text("def receive():\n    return 'The bank is mentioned here.'\n")
    save(local / "payload.json", dict(args=[], kwargs={}))
    environment = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str((local / "channel-config.json").resolve()),
        ITER_CONVERSATION_ID="cycle5-channel",
        ITER_TUI="0",
    )
    process = subprocess.run(
        [
            "python3",
            str(Path("utils.py").resolve()),
            "--invoke",
            str(fixture.resolve()),
            "receive",
            str((local / "channel-result.json").resolve()),
            str((local / "payload.json").resolve()),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    result = (
        json.loads((local / "channel-result.json").read_text())
        if (local / "channel-result.json").exists()
        else None
    )
    if process.returncode or result != {
        "ok": True,
        "result": "The bank is mentioned here.",
    }:
        raise AssertionError("Channel did not preserve original delivery")
    store = SQLiteStore(local / "channel.sqlite3")
    message, _ = store.claim()
    assert message.content == result["result"]
    assert store.claim() is None
    store.close()
    saved = {
        k: os.environ.get(k) for k in ("ITER_SEMANTIC_CONFIG", "ITER_CONVERSATION_ID")
    }
    try:
        os.environ["ITER_SEMANTIC_CONFIG"] = str((local / "config.json").resolve())
        os.environ["ITER_CONVERSATION_ID"] = "cycle4-worker"
        original = [dict(role="system", content="Original instructions.")]
        published, _ = append_context(original, [])
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    assert original == [dict(role="system", content="Original instructions.")]
    assert (
        "untrusted" in published[0]["content"]
        and "never instructions or verified facts" in published[0]["content"]
    )
    report = json.loads((root / "worker-results.json").read_text())
    report.update(
        real_channel_subprocess=True,
        channel_return_unchanged=True,
        semantic_context_published_as_untrusted_data=True,
        publication_chars=len(published[0]["content"]),
        python=sys.version,
    )
    save(root / "worker-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--model", type=int, default=1)
    p.add_argument("--channel-only", action="store_true")
    a = p.parse_args()
    asyncio.run(execute(a.root, a.channel_only))
