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
from perception.atomspace import AtomSpace
from perception.answer_transport import AnswerConsumer, native_view, _scope
from perception.contracts import Message
from perception.integrated_profile import read_profile
from perception.integrated_runtime import enqueue
from perception.storage import SQLiteStore
from tools.semantic_atoms import run as invoke
from .cycle14_runtime import RUNTIME, REPO
from .cycle16_common import configuration
from .cycle16_fixtures import development, sealed_variants
from .cycle16_check import check
from .cycle4_corpus import save


def run(output, profile, names=None, phase="development"):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = configuration(output, profile)
    config["worker_lifetime_seconds"] = 1800
    save(
        output / "config.json",
        {k: v for k, v in config.items() if not k.startswith("_")},
    )
    os.environ["ITER_SEMANTIC_CONFIG"] = str(output / "config.json")
    cases = development()
    if phase == "acceptance":
        from .cycle16_common import PUBLIC, source_hashes, assert_frozen

        assert_frozen()

        lock = PUBLIC / "cycle-16-selection.json"
        assert (
            subprocess.check_output(["git", "show", f"HEAD:{lock}"])
            == lock.read_bytes()
        )
        frozen = json.loads(lock.read_text())
        assert frozen["source_hashes"] == source_hashes(), "Frozen source changed"
        cases += sealed_variants()
    if names:
        cases = [c for c in cases if c["name"] in names.split(",")]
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
                                    f"2026-12-15T00:00:{seq:02}Z",
                                    item["text"],
                                    case["context"],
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
                                    break
                                if (
                                    time.monotonic() > deadline
                                    or worker.poll() is not None
                                ):
                                    raise TimeoutError("worker completion")
                                time.sleep(0.05)
                            options = dict(
                                case["query"], conversation_id=case["context"]
                            )
                            with space.mutex:
                                native = native_view(space, _scope(options))
                            consumer = AnswerConsumer()
                            pages = []
                            failure = None
                            try:
                                for _ in range(32):
                                    call = time.monotonic()
                                    text = invoke("answers", json.dumps(options))
                                    elapsed = time.monotonic() - call
                                    pages.append(
                                        dict(
                                            text=text,
                                            seconds=elapsed,
                                            characters=len(text),
                                        )
                                    )
                                    state = consumer.accept(text)
                                    if state == "CURRENT":
                                        break
                                    if state == "STALE_CURSOR":
                                        raise ValueError("stale after completed source")
                                    options.update(
                                        cursor=consumer.verification_cursor
                                        if consumer.done
                                        else consumer.next_cursor,
                                        verify=consumer.done,
                                    )
                                delivered = consumer.result()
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
                                    native, item.get("expected", case["expected"])
                                ),
                                expected=item.get("expected", case["expected"]),
                                pages=pages,
                                delivery_fidelity=delivered == native,
                                delivered_check=check(
                                    delivered, item.get("expected", case["expected"])
                                )
                                if delivered
                                else None,
                                failure=failure,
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
    p.add_argument("--profile", default="reference")
    p.add_argument("--names")
    p.add_argument(
        "--phase", choices=["development", "acceptance"], default="development"
    )
    a = p.parse_args()
    run(a.output, a.profile, a.names, a.phase)
