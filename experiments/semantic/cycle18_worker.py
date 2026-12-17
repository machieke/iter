"""Configured real-ingress worker diagnostics and delivered-page reconstruction."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace, ARITIES, variable as V
from perception.answer_transport import native_view, _scope
from perception.answer_workflow import Delivery
from perception.contracts import Message
from perception.integrated_profile import read_profile
from perception.integrated_runtime import enqueue
from perception.storage import SQLiteStore
from tools.semantic_atoms import run as invoke
from .cycle14_runtime import RUNTIME, REPO
from .cycle18_common import configuration, assert_frozen
from .cycle16_fixtures import (
    development as legacy_development,
    sealed_variants as legacy_variants,
)
from .cycle18_check import check
from .cycle18_fixtures import ordered_expectations
from .cycle4_corpus import save


def snapshot(space):
    """Diagnostic-only bounded per-signature reads; answer contract unchanged."""
    return [
        a
        for head, arity in dict(ARITIES, Delta=2).items()
        for a in space.query([head] + [V(str(i)) for i in range(arity)], limit=10000)
    ]


def run(output, profile, names=None, phase="development"):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["ITER_RUNTIME_V17"] = "1"
    os.environ["ITER_RUNTIME_V18"] = "1"
    os.environ["ITER_NATIVE_TRACE"] = str(output / "native-trace.jsonl")
    config = configuration(output, profile)
    config["worker_lifetime_seconds"] = 1800
    save(
        output / "config.json",
        {k: v for k, v in config.items() if not k.startswith("_")},
    )
    os.environ["ITER_SEMANTIC_CONFIG"] = str(output / "config.json")
    if phase == "legacy":
        cases = legacy_development() + legacy_variants()
        if profile in {"S17", "S18"}:
            for case in cases:
                if case["name"] in {
                    "reference-clarification",
                    "variant-clarification-withdrawal",
                }:
                    original = case["messages"][1]
                    before = original["expected"]
                    for item in case["messages"][2:3]:
                        for spec in item["expected"]:
                            spec.update(
                                message=original["id"],
                                source_version=before[0]["source_version"],
                            )
                    if len(case["messages"]) == 4:
                        case["messages"][3]["expected"] = before
    else:
        lock = json.loads(
            Path("docs/semantic-perception/cycle-18-fixture-lock.json").read_text()
        )
        if phase == "acceptance":
            assert_frozen()
            cases = lock["variants"]
        elif phase == "exposed":
            old = json.loads(
                Path("docs/semantic-perception/cycle-17-fixture-lock.json").read_text()
            )
            cases = old["development"] + old["variants"]
        else:
            cases = lock["development"]
    if names:
        cases = [c for c in cases if c["name"] in names.split(",")]
    cases = ordered_expectations(cases)
    save(output / "expectations-before-ingress.json", cases)
    records = []
    start = time.monotonic()
    with AtomSpace(output / "native", RUNTIME) as space:
        with AtomServer(config["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            with (output / "worker.log").open("w") as log:
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "perception",
                        "worker",
                        "--config",
                        str(output / "config.json"),
                    ],
                    cwd=REPO,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    while not read_profile(space):
                        if worker.poll() is not None or time.monotonic() - start > 90:
                            raise RuntimeError("worker startup")
                        time.sleep(0.05)
                    for case in cases:
                        began = time.monotonic()
                        for seq, item in enumerate(case["messages"]):
                            receipt = enqueue(
                                config,
                                Message(
                                    item["id"],
                                    "fixture",
                                    item.get("source", "alice"),
                                    item.get(
                                        "timestamp", f"2026-12-15T00:00:{seq:02}Z"
                                    ),
                                    item["text"],
                                    item.get("context", case["context"]),
                                    item.get("provenance", {}),
                                ),
                            )
                            deadline = time.monotonic() + 180
                            while True:
                                queue = SQLiteStore(config["database"])
                                job = queue.connection.execute(
                                    "SELECT status,error FROM jobs WHERE message_id=?",
                                    (item["id"],),
                                ).fetchone()
                                queue.close()
                                if job and job["status"] in {
                                    "done",
                                    "failed",
                                    "cancelled",
                                }:
                                    if job["status"] != "done":
                                        break

                                    q = SQLiteStore(config["database"])
                                    pending = q.connection.execute(
                                        "SELECT 1 FROM jobs j JOIN messages m ON m.id=j.message_id WHERE m.conversation=? AND j.status IN ('pending','running') LIMIT 1",
                                        (case["context"],),
                                    ).fetchone()
                                    q.close()
                                    recovery = []
                                    if profile in {"S17", "S18"}:
                                        from perception.contextual_revision import (
                                            revision_work,
                                        )

                                        recovery = revision_work(space, case["context"])
                                    if not pending and not recovery:
                                        break
                                if (
                                    time.monotonic() > deadline
                                    or worker.poll() is not None
                                ):
                                    raise TimeoutError("worker completion")
                                time.sleep(0.05)
                            restart = None
                            if item.get("restart"):
                                from .cycle14_runtime import semantic

                                old_atoms = semantic(snapshot(space))
                                old_pid = worker.pid
                                worker.terminate()
                                worker.wait(timeout=10)
                                worker = subprocess.Popen(
                                    [
                                        sys.executable,
                                        "-m",
                                        "perception",
                                        "worker",
                                        "--config",
                                        str(output / "config.json"),
                                    ],
                                    cwd=REPO,
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                )
                                restart_started = time.monotonic()
                                while True:
                                    queue = SQLiteStore(config["database"])
                                    ready = queue.connection.execute(
                                        "SELECT value FROM metadata WHERE key='executed_profile'"
                                    ).fetchone()
                                    queue.close()
                                    if (
                                        ready
                                        and json.loads(ready[0]).get("pid")
                                        == worker.pid
                                    ):
                                        break
                                    if (
                                        worker.poll() is not None
                                        or time.monotonic() - restart_started > 90
                                    ):
                                        raise TimeoutError("Restart readiness")
                                    time.sleep(0.05)
                                restart = dict(
                                    old_pid=old_pid,
                                    new_pid=worker.pid,
                                    seconds=time.monotonic() - restart_started,
                                    semantic_equal=old_atoms
                                    == semantic(snapshot(space)),
                                )
                            options = dict(
                                case["query"], conversation_id=case["context"]
                            )
                            with space.mutex:
                                native = native_view(space, _scope(options))
                            # The query remains in the declared context even when
                            # this prefix ingresses a provenance distractor elsewhere.
                            applicable = [
                                r["id"]
                                for r in case["messages"][: seq + 1]
                                if r.get("context", case["context"]) == case["context"]
                            ]
                            target = applicable[-1] if applicable else None
                            delivery = Delivery(options, target)
                            readiness_text = invoke(
                                "jobs",
                                json.dumps(
                                    dict(
                                        conversation_id=case["context"],
                                        required_message=target,
                                        wait_seconds=3.0,
                                    )
                                ),
                            )
                            delivery.progress(readiness_text)
                            consumer = delivery.reader
                            pages = []
                            failure = None
                            try:
                                for _ in range(32):
                                    call = time.monotonic()
                                    text = invoke(
                                        "answers", json.dumps(delivery.answer_options())
                                    )
                                    elapsed = time.monotonic() - call
                                    pages.append(
                                        dict(
                                            text=text,
                                            seconds=elapsed,
                                            characters=len(text),
                                        )
                                    )
                                    delivered_view = delivery.accept(text)
                                    if delivery.retries:
                                        raise ValueError("stale after completed source")
                                    if delivered_view is not None:
                                        break
                                delivered = consumer.result()
                                if not delivery.ready or not consumer.semantic_complete:
                                    raise ValueError(
                                        "Fresh snapshot does not complete semantic work"
                                    )
                            except Exception as error:
                                failure = repr(error)
                                delivered = None
                            record = dict(
                                case=case["name"]
                                + (
                                    f":prefix-{seq}"
                                    if len(case["messages"]) > 1
                                    else ""
                                ),
                                scenario=case["name"],
                                prefix=seq,
                                profile=profile,
                                job=dict(job),
                                receipt=receipt,
                                native=native,
                                native_check=check(
                                    native,
                                    item.get("expected", case.get("expected", [])),
                                    item.get("alternatives"),
                                ),
                                expected=item.get("expected", case.get("expected", [])),
                                pages=pages,
                                readiness=readiness_text,
                                semantic_complete=consumer.semantic_complete,
                                delivery_fidelity=delivered == native,
                                delivered_check=check(
                                    delivered,
                                    item.get("expected", case.get("expected", [])),
                                    item.get("alternatives"),
                                )
                                if delivered
                                else None,
                                failure=failure,
                                restart=restart,
                                alternatives=item.get("alternatives"),
                                seconds=time.monotonic() - began,
                            )
                            records.append(record)
                            save(
                                output / "results.json",
                                dict(
                                    profile=read_profile(space),
                                    records=records,
                                    seconds=time.monotonic() - start,
                                ),
                            )
                            print(
                                json.dumps(
                                    {
                                        k: record[k]
                                        for k in (
                                            "case",
                                            "native_check",
                                            "delivery_fidelity",
                                            "failure",
                                        )
                                    }
                                ),
                                flush=True,
                            )
                    save(output / "atoms.json", snapshot(space))
                finally:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--profile", default="S18")
    p.add_argument("--names")
    p.add_argument(
        "--phase",
        choices=["development", "acceptance", "legacy", "exposed"],
        default="development",
    )
    a = p.parse_args()
    run(a.output, a.profile, a.names, a.phase)
