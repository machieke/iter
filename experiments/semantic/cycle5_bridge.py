"""Local authored PLN bridge and persistent-worker withdrawal/restart verification."""

import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from perception.contracts import UNKNOWN, Evidence, Message, digest, record
from perception.derived import reconcile_reasoner_snapshot
from perception.memory import WorkingMemory
from perception.pln import TruthValue
from perception.storage import SQLiteStore
from perception.worker import run_worker

from .cycle4_corpus import save
from .cycle4_pln import calibration
from .cycle5_pln import REVISION


def query(petta, assumption):
    petta = Path(petta).resolve()
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=petta, text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("Unverified PLN revision")
    lib = petta / "lib/lib_pln"
    if any(c.isspace() or c in '()"' for c in str(lib)):
        raise ValueError("Unsafe fixed library path")
    # Only these fixed atoms enter MeTTa. Incoming text and candidate IDs never do.
    cue = assumption["cue"]
    if cue not in ("river", "cash", None):
        raise ValueError("Unknown authored assumption")
    premise = "" if cue is None else f"(Sentence ((Cue ref {cue}) (stv 0.9 0.8)) (1))"
    code = f"""!(import! &self {lib})
(= (kb) ({premise}
 (Sentence ((Implication (Cue ref river) (Compatible ref riverbank)) (stv 0.95 0.9)) (2))
 (Sentence ((Implication (Compatible ref riverbank) (Conclusion ref riverbank)) (stv 0.9 0.9)) (3))
 (Sentence ((Implication (Cue ref cash) (Compatible ref finance)) (stv 0.95 0.9)) (4))
 (Sentence ((Implication (Compatible ref finance) (Conclusion ref finance)) (stv 0.9 0.9)) (5))))
!(println! (bridge riverbank (PLN.Query (kb) (Conclusion ref riverbank) 12 40 40)))
!(println! (bridge finance (PLN.Query (kb) (Conclusion ref finance) 12 40 40)))
"""
    with tempfile.TemporaryDirectory(prefix="cycle5-bridge-") as temporary:
        path = Path(temporary) / "query.metta"
        path.write_text(code)
        completed = subprocess.run(
            ["bash", str(petta / "run.sh"), str(path)],
            cwd=petta,
            capture_output=True,
            text=True,
            timeout=30,
        )
    if completed.returncode:
        raise RuntimeError("Actual PeTTa query failed")
    output = re.sub(r"\x1b\[[0-9;]*m", "", completed.stdout)
    matches = {
        name: TruthValue(float(s), float(c))
        for name, s, c in re.findall(
            r"\(bridge (riverbank|finance) \(\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)", output
        )
    }
    expected = set() if cue is None else {"riverbank" if cue == "river" else "finance"}
    if set(matches) != expected or any(
        f"(bridge {name} ())" not in output
        for name in {"riverbank", "finance"} - expected
    ):
        raise AssertionError("Unexpected actual PLN inference or alternative")
    return matches, digest(code)


def bridge(petta, assumptions):
    payload = json.load(sys.stdin)
    assumption = json.loads(Path(assumptions).read_text())
    truths, program_hash = query(petta, assumption)
    conversion, _ = calibration()
    spans = defaultdict(set)
    for h in payload["interpretations"]:
        spans[h["span_id"]].add(h["candidate_concept_id"])
    evidence = []
    for span, candidates in sorted(spans.items()):
        if candidates != {"riverbank", "finance", UNKNOWN} or not truths:
            continue
        concept, truth = next(iter(truths.items()))
        likelihoods = {c: 1.0 for c in candidates}
        likelihoods[concept] = conversion.likelihood_ratio(
            truth, "authored-compatibility"
        )
        evidence.append(
            Evidence(
                "pln:" + digest([span, assumption, program_hash]),
                span,
                "relational",
                likelihoods,
                truth.confidence,
                "authored-source",
                conversion.calibration_id,
                ["authored-observation:" + str(assumption["version"])],
                dict(
                    epistemic_status="attributed authored assumption, not verified fact",
                    source_id="fixture-source",
                    assumption=assumption,
                    pln_strength=truth.strength,
                    pln_confidence=truth.confidence,
                    program_hash=program_hash,
                    posterior_is_truth=False,
                ),
            )
        )
    print(json.dumps(dict(schema_version=1, evidence=[record(e) for e in evidence])))


async def verify(root, petta):
    root = Path(root)
    local = root / "pln-worker"
    local.mkdir(exist_ok=True)
    if (local / "state.sqlite3").exists():
        raise ValueError("Preserve prior verification; use a fresh root")
    conversion, calibration_report = calibration()
    save(
        local / "concepts.json",
        [
            dict(concept_id=c, aliases=["bank"], semantic_prototypes=[])
            for c in ("riverbank", "finance")
        ],
    )
    command = [
        sys.executable,
        "-m",
        "experiments.semantic.cycle5_bridge",
        "bridge",
        "--petta",
        str(Path(petta).resolve()),
        "--assumptions",
        str((local / "assumptions.json").resolve()),
    ]
    save(
        local / "config.json",
        dict(
            schema_version=1,
            database="state.sqlite3",
            concepts="concepts.json",
            encoders=[],
            budget_seconds=30,
            max_operations=2,
            context_messages=8,
            reasoner_snapshot_owner="cycle5-authored-pln",
            pln_bridge=dict(
                command=command, calibration_ids=[conversion.calibration_id]
            ),
        ),
    )
    store = SQLiteStore(local / "state.sqlite3")
    task = asyncio.create_task(run_worker(str(local / "config.json")))
    results = []
    drift = 0.0
    restart_drift = 0.0
    last = None
    try:
        for i in range(16):
            cue = ("river", None, "cash", "cash")[i % 4]
            # Last step repeats the same source observation across a worker restart.
            version = i - 1 if i % 4 == 3 else i
            save(local / "assumptions.json", dict(version=version, cue=cue))
            if i % 4 == 3:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                task = asyncio.create_task(run_worker(str(local / "config.json")))
            message = Message(
                f"pln-worker:{i}",
                "fixture",
                "authored-source",
                f"2026-12-01T00:00:{i:02}Z",
                "bank",
                "cycle5-pln-worker",
            )
            start = time.perf_counter()
            store.enqueue(message)
            while True:
                if task.done():
                    await task
                    raise RuntimeError("Worker exited")
                outputs = [
                    o
                    for o in store.latest(message.conversation_id, 30)
                    if o["message_id"] == message.message_id
                    and o["stage"] == "complete"
                ]
                if outputs:
                    break
                if store.status().get("failed") or time.perf_counter() - start > 45:
                    raise RuntimeError("PLN worker failed; inspect retained database")
                await asyncio.sleep(0.03)
            state = store.load_state(message.conversation_id)
            memory = WorkingMemory.restore(state["memory"])
            current_spans = {h["span_id"] for h in outputs[-1]["hypotheses"]}
            active = [
                e
                for e in memory.evidence.values()
                if e.active and e.span_id in current_spans
            ]
            rebuilt = WorkingMemory()
            for span in current_spans:
                rebuilt.activate(span, memory.candidates[span])
            reconcile_reasoner_snapshot(
                rebuilt, active, current_spans, "cycle5-authored-pln"
            )
            actual = {
                (s, h.candidate_concept_id): h.probability
                for s in current_spans
                for h in memory.hypotheses[s]
            }
            oracle = {
                (s, h.candidate_concept_id): h.probability
                for s in current_spans
                for h in rebuilt.hypotheses[s]
            }
            error = max(abs(actual[k] - oracle[k]) for k in actual)
            drift = max(drift, error)
            if i % 4 == 3:
                restart_drift = max(
                    restart_drift,
                    max(abs(actual[k] - last[k]) for k in actual.keys() & last.keys()),
                )
            current_span = next(
                s["span_id"]
                for s in outputs[-1]["spans"]
                if s["message_id"] == message.message_id
            )
            posterior = {
                h.candidate_concept_id: h.probability
                for h in memory.hypotheses[current_span]
            }
            expected = "finance" if cue == "cash" else "riverbank"
            if cue is None:
                assert not active and posterior == {
                    "finance": 0.4,
                    "riverbank": 0.4,
                    UNKNOWN: 0.2,
                }
            else:
                assert max(posterior, key=posterior.get) == expected
            results.append(
                dict(
                    cycle=i,
                    cue=cue,
                    seconds=time.perf_counter() - start,
                    posterior=posterior,
                    rebuild_drift=error,
                    active_evidence=len(active),
                    retired_evidence=sum(
                        not e.active for e in memory.evidence.values()
                    ),
                )
            )
            last = actual
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        status = store.status()
        store.close()
    assert drift <= 1e-10 and restart_drift <= 1e-10
    save(
        root / "pln-worker-results.json",
        dict(
            status="PASS",
            processed=status,
            cycles=16,
            restarts=4,
            max_posterior_rebuild_drift=drift,
            max_restart_drift=restart_drift,
            actual_pln=True,
            actual_persistent_worker=True,
            query_encoders=0,
            source_annotation="gold authored assumptions",
            automatic_annotation_arm="DEFERRED: no automatic natural-language truth calibration",
            no_reasoning_prior={"finance": 0.4, "riverbank": 0.4, UNKNOWN: 0.2},
            calibration=calibration_report,
            normalized_posterior_is_pln_truth=False,
            defaults_changed=False,
            hosted_llm_invoked=False,
            scope="Bridge issues fresh PLN queries per authoritative snapshot; separate retained-state PLN fixture verifies long-running inference. Rebuild uses accepted evidence and tests memory equivalence, not independent truth calibration.",
            results=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["bridge", "verify"])
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--petta", required=True)
    p.add_argument("--assumptions")
    a = p.parse_args()
    if a.phase == "bridge":
        bridge(a.petta, a.assumptions)
    else:
        asyncio.run(verify(a.root, a.petta))
