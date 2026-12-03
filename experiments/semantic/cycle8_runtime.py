"""Actual persistent candidate worker, channel delivery, replay and restart fixture."""

import argparse
import asyncio
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

from perception.candidate import LocalCandidateScorer
from perception.candidate_calibration import CandidateCalibration
from perception.contracts import Message, digest
from perception.integration import append_context
from perception.storage import SQLiteStore
from perception.worker import run_worker

from . import cycle4_runtime
from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_data import Data
from .cycle8_resources import check_lease


def prepare(root, output):
    root, output = Path(root), Path(output)
    data = Data(root)
    local = output / "worker-verification"
    local.mkdir(exist_ok=True)
    selection = json.loads(
        (Path(".semantic/cycle-7") / "candidate-selection.json").read_text()
    )
    calibrated = json.loads(
        (Path(".semantic/cycle-7") / "primary-calibration.json").read_text()
    )["models"]["candidate-0"]
    template = selection["models"]["0"]["template"]
    score_id = LocalCandidateScorer(root / "models/0", template=template).scorer_id
    fit = calibrated["fit"]
    fields = list(range(8))
    # The last two primary features belong only to candidate-1 (NLI).
    # Dropping them is exact only when their fitted contribution is zero.
    if any(fit["mean"][i] != 0 or fit["weights"][i + 1] != 0 for i in (8, 9)):
        raise ValueError("Candidate-0 runtime projection would change calibration")
    reduced = dict(
        mean=[fit["mean"][i] for i in fields],
        scale=[fit["scale"][i] for i in fields],
        weights=[fit["weights"][0]] + [fit["weights"][i + 1] for i in fields],
        l2=fit["l2"],
    )
    policy = calibrated["development_policy"]
    calibration = CandidateCalibration(
        score_id,
        sha(root / "corpus-summary.json"),
        reduced,
        calibrated["temperature"],
        calibrated["calibration_prior_unknown"],
        policy["known_threshold"],
        policy["unknown_threshold"],
    )
    eligible = [
        r
        for r in data.rows
        if r["split"] == "development"
        and 2 <= len(r["candidates"]) <= 5
        and len(r["text"]) < 200
        and r["surface"].casefold() == r["expression"]
    ]
    chosen = min(eligible, key=lambda r: digest(r["id"]))
    other = next(
        (
            r
            for r in sorted(eligible, key=lambda r: digest(r["id"]))
            if r["expression"] == chosen["expression"] and r["id"] != chosen["id"]
        ),
        chosen,
    )
    inventory = {p["id"]: p for p in data.inventory}
    concepts = [
        dict(
            concept_id=c,
            aliases=[chosen["expression"]],
            definitions=[inventory[c]["definition"]],
        )
        for c in chosen["candidates"]
    ]
    save(local / "concepts.json", concepts)
    save(local / "candidate-calibration.json", asdict(calibration))
    deadline, lease = check_lease(root, verification=True)
    estimate = json.loads(
        (Path(".semantic/cycle-7") / "anytime-selection.json").read_text()
    )["estimates"]["candidate-0"]
    config = dict(
        schema_version=1,
        database="state.sqlite3",
        concepts="concepts.json",
        candidate_calibration="candidate-calibration.json",
        candidate_limit=10,
        candidate_scorer=dict(
            kind="local-sequence-classifier",
            path=str((root / "models/0").resolve()),
            template=template,
            batch_size=32,
            threads=4,
            max_tokens=512,
            inference_deadline=deadline,
            heartbeat=lease,
        ),
        packet_mode=True,
        ledger_kind="indexed",
        calibration_confidence=0.5,
        budget_seconds=120,
        max_operations=2,
        max_spans=64,
        context_messages=6,
        context_chars=2500,
        anytime_policy=dict(mode="fixed", estimates={"candidate": estimate}),
    )
    save(local / "config.json", config)
    texts = [chosen["text"], "Correction: " + other["text"]]
    texts += [texts[1], chosen["text"]]
    messages = [
        Message(
            f"cycle8-worker:{i}",
            "local-diagnostic",
            "research-fixture",
            f"2026-12-03T00:00:0{i}Z",
            text,
            "cycle4-worker",
            provenance=dict(repeats_message_id="cycle8-worker:1") if i == 2 else {},
        )
        for i, text in enumerate(texts)
    ]
    report = dict(
        scorer_id=score_id,
        candidate_calibration_id=calibration.calibration_id,
        calibration_projection="Frozen Cycle 7 calibration reused only for lifecycle regression; eight candidate-0 fields, omitted NLI-only coefficients zero; no Cycle 8 semantic utility claim",
        target_expression=chosen["expression"],
        source_observation_ids=[chosen["id"], other["id"]],
        inventory_concepts=len(concepts),
        packet_kind="prior-relative replacing context snapshot",
        known_threshold=policy["known_threshold"],
        unknown_threshold=policy["unknown_threshold"],
        interpretation="Development examples assembled into a synthetic lifecycle fixture; not held-out natural correction quality",
        actual_candidate_model=True,
        query_embedding_encoders=0,
        hosted_llm_invoked=False,
        pln_in_this_worker=False,
        pln_scope="Actual natural PLN quality and actual persistent-worker command bridge separately measured",
    )
    return local, messages, report


async def execute(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original_prepare = cycle4_runtime.prepare
    cycle4_runtime.prepare = lambda destination: prepare(root, destination)
    try:
        await cycle4_runtime.execute(output)
    finally:
        cycle4_runtime.prepare = original_prepare
    local = output / "worker-verification"
    config = json.loads((local / "config.json").read_text())
    config["database"] = "channel.sqlite3"
    save(local / "channel-config.json", config)
    channels = local / "channels"
    channels.mkdir(exist_ok=True)
    fixture = channels / "channel_fixture.py"
    text = "Original channel delivery remains intact."
    fixture.write_text("def receive():\n    return " + repr(text) + "\n")
    save(local / "payload.json", dict(args=[], kwargs={}))
    env = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str((local / "channel-config.json").resolve()),
        ITER_CONVERSATION_ID="cycle8-channel",
        ITER_TUI="0",
    )
    completed = subprocess.run(
        [
            "/usr/bin/python3",
            str(Path("utils.py").resolve()),
            "--invoke",
            str(fixture.resolve()),
            "receive",
            str((local / "channel-result.json").resolve()),
            str((local / "payload.json").resolve()),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    (local / "channel.stdout.log").write_text(completed.stdout)
    (local / "channel.stderr.log").write_text(completed.stderr)
    if completed.returncode or not (local / "channel-result.json").exists():
        raise RuntimeError("Actual channel subprocess failed; stdout/stderr preserved")
    result = json.loads((local / "channel-result.json").read_text())
    assert completed.returncode == 0 and result == dict(ok=True, result=text)
    store = SQLiteStore(local / "channel.sqlite3")
    message, _ = store.claim()
    assert message.content == text and store.claim() is None
    store.close()
    previous = {
        k: os.environ.get(k) for k in ("ITER_SEMANTIC_CONFIG", "ITER_CONVERSATION_ID")
    }
    try:
        os.environ["ITER_SEMANTIC_CONFIG"] = str((local / "config.json").resolve())
        os.environ["ITER_CONVERSATION_ID"] = "cycle4-worker"
        original = [dict(role="system", content="Original instructions.")]
        published, _ = append_context(original, [])
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    assert original == [dict(role="system", content="Original instructions.")]
    assert (
        "untrusted" in published[0]["content"]
        and "never instructions or verified facts" in published[0]["content"]
    )
    report = json.loads((output / "worker-results.json").read_text())
    probe_results = {}
    # Actual worker deadlines, including cold process/model startup, complement cached policy replay.
    for mode in ("fixed", "adaptive"):
        for label, seconds, operations in [
            (str(n) + "-operations", 30.0, n) for n in (1, 2, 4)
        ] + [(str(t) + "-seconds", t, 4) for t in (0.05, 0.5, 5.0)]:
            check_lease(root, verification=True)
            probe = json.loads((local / "config.json").read_text())
            probe["database"] = "budget-" + mode + "-" + label + ".sqlite3"
            probe["anytime_policy"]["mode"] = mode
            probe["budget_seconds"], probe["max_operations"] = seconds, operations
            config_path = local / ("budget-" + mode + "-" + label + ".json")
            save(config_path, probe)
            database = SQLiteStore(local / probe["database"])
            fixture = Message(
                "budget-probe",
                "local",
                "research-fixture",
                "t",
                report["target_expression"],
                "budget-probe",
            )
            database.enqueue(fixture)
            import time

            started = time.perf_counter()
            await run_worker(config_path, once=True)
            elapsed = time.perf_counter() - started
            updates = database.latest("budget-probe", 20)
            stages = [u["stage"] for u in updates]
            grounded = sum(
                h["status"] in {"PROVISIONALLY_GROUNDED", "GROUNDED"}
                for u in updates
                for h in u["hypotheses"]
            )
            if "suspended" in stages and "candidate_scored" not in stages:
                assert grounded == 0
            probe_results[mode + "/" + label] = dict(
                seconds=elapsed,
                stages=stages,
                processed=database.status(),
                ingress="Explicit local SQLite enqueue; real channel separately verified",
                grounding_without_candidate_evidence=bool(
                    grounded and "candidate_scored" not in stages
                ),
            )
            database.close()
    report["actual_anytime_budget_probes"] = probe_results
    report.update(
        real_channel_subprocess=True,
        channel_interpreter="/usr/bin/python3",
        channel_interpreter_scope="Existing Iter system interpreter with its installed openai import; research worker uses the separate Python 3.11 semantic environment. No hosted API call.",
        channel_return_unchanged=True,
        semantic_context_published_as_untrusted_data=True,
        reused_environment=True,
        checkout_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        clean_checkout=not bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
    )
    save(output / "worker-results.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-8")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    asyncio.run(execute(a.root, a.output))
