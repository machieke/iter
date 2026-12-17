"""Bounded real-service/helper controls with authored operational state only."""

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
from perception.contracts import Message
from perception.integrated_profile import load_profile, publish_profile
from perception.storage import SQLiteStore
from .cycle14_runtime import REPO, RUNTIME
from .cycle18_common import configuration
from .cycle4_corpus import save


def run(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = configuration(out, "S18")
    save(out / "config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    profile = load_profile(cfg)
    env = dict(
        os.environ,
        ITER_RUNTIME_V17="1",
        ITER_RUNTIME_V18="1",
        ITER_SEMANTIC_CONFIG=str(out / "config.json"),
        PYTHONPATH=str(REPO),
    )
    calls = []

    def invoke(action, options):
        number = len(calls)
        request, response = (
            out / f"request-{number}.json",
            out / f"response-{number}.json",
        )
        save(
            request,
            dict(args=[], kwargs=dict(action=action, payload=json.dumps(options))),
        )
        started = time.monotonic()
        p = subprocess.run(
            [
                sys.executable,
                str(REPO / "utils.py"),
                "--invoke",
                str(REPO / "tools/semantic_atoms.py"),
                "run",
                str(response),
                str(request),
            ],
            env=env,
            capture_output=True,
            timeout=5,
        )
        value = json.loads(response.read_text())
        record = dict(
            action=action,
            options=options,
            seconds=time.monotonic() - started,
            exit_code=p.returncode,
            result=value,
            stderr=p.stderr.decode(),
        )
        calls.append(record)
        save(out / "calls.json", calls)
        assert p.returncode == 0 and value["ok"] and record["seconds"] < 5
        text = value["result"]
        assert len(text) <= 5000
        return json.loads(text)

    store = SQLiteStore(cfg["database"])
    message = Message(
        "m", "authored-test", "author", "0", "She repaired the pump.", "c"
    )
    store.enqueue(message)
    with store.connection:
        store.connection.execute("UPDATE jobs SET status='done'")
    work = ["Work", "o", "v", "revise-context", "authored-contract", 0]
    checks = {}
    try:
        with AtomSpace(out / "native", RUNTIME) as space:
            publish_profile(space, profile)
            space.apply(
                "authored-operational-state",
                [
                    ["Message", "m", "c", "author", "0", message.content, 0],
                    ["Occurrence", "o", "m", [[0, 3]], "She", ["PRON"]],
                    ["Proposal", "cv", "CONTEXT_VERSION", "c", [], "ACTIVE_INPUT"],
                    ["Active", "cv"],
                    [
                        "Proposal",
                        "v",
                        "EVIDENCE_VERSION",
                        "m",
                        "origin",
                        "ACTIVE_INPUT",
                    ],
                    ["Active", "v"],
                    [
                        "Proposal",
                        "sp",
                        "SOURCE_PROFILE",
                        "m",
                        ["v", profile["id"]],
                        "OPERATIONAL_NOT_SUPPORT",
                    ],
                    work,
                ],
            )
            with AtomServer(cfg["atom_socket"], space) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    pending = invoke(
                        "jobs", dict(conversation_id="c", required_message="m")
                    )
                    assert not pending["result"]["readiness"]["ready"]
                    assert pending["result"]["pending_revisions"]
                    checks["sql_done_native_pending"] = True

                    def complete():
                        time.sleep(2.7)
                        space.apply("finish-native-work", [], [work])

                    transition = threading.Thread(target=complete)
                    transition.start()
                    ready = invoke(
                        "jobs",
                        dict(
                            conversation_id="c",
                            required_message="m",
                            wait_seconds=3,
                            expected_versions={"m": "v"},
                        ),
                    )
                    transition.join()
                    receipt = ready["result"]["readiness"]
                    assert receipt["ready"] and 2 <= receipt["probes"] <= 14
                    assert 2 <= receipt["wait_seconds"] <= 3.2
                    checks["near_boundary_transition_and_response_assembly"] = receipt
                    mismatch = invoke(
                        "jobs",
                        dict(
                            conversation_id="c",
                            required_message="m",
                            wait_seconds=0.1,
                            expected_versions={"m": "obsolete"},
                        ),
                    )
                    assert not mismatch["result"]["readiness"]["ready"]
                    assert not mismatch["result"]["readiness"]["versions_match"]
                    checks["expected_version_checked_inside_wait_and_response"] = True
                    with store.connection:
                        store.connection.execute("UPDATE jobs SET status='failed'")
                    failed = invoke("jobs", dict(conversation_id="c", wait_seconds=3))
                    assert failed["result"]["readiness"]["status"] == "FAILED"
                    checks["failure_not_ready"] = True
                    with store.connection:
                        store.connection.execute("UPDATE jobs SET status='done'")
                    additions = []
                    for i in range(20):
                        mid, version = f"extra-{i}", f"extra-version-{i}"
                        msg = Message(
                            mid,
                            "authored-test",
                            "author",
                            str(i),
                            "No additional semantic claim.",
                            "c",
                        )
                        store.enqueue(msg)
                        additions += [
                            ["Message", mid, "c", "author", str(i), msg.content, i + 1],
                            [
                                "Proposal",
                                version,
                                "EVIDENCE_VERSION",
                                mid,
                                "origin",
                                "ACTIVE_INPUT",
                            ],
                            ["Active", version],
                            [
                                "Proposal",
                                "profile-" + mid,
                                "SOURCE_PROFILE",
                                mid,
                                [version, profile["id"]],
                                "OPERATIONAL_NOT_SUPPORT",
                            ],
                        ]
                    space.apply("many-authored-status-records", additions)
                    with store.connection:
                        store.connection.execute("UPDATE jobs SET status='done'")
                    omitted = invoke("jobs", dict(conversation_id="c"))
                    assert omitted["result"]["jobs_omitted"] > 0
                    assert (
                        not omitted["result"]["readiness"]["ready"]
                        and not omitted["result"]["semantic_complete"]
                    )
                    checks["serialized_status_omission_not_ready"] = omitted["result"][
                        "jobs_omitted"
                    ]
                finally:
                    server.shutdown()
                    thread.join()
        save(
            out / "results.json",
            dict(
                status="PASS",
                checks=checks,
                calls=len(calls),
                max_helper_seconds=max(c["seconds"] for c in calls),
                source="MARKED_AUTHORED_MECHANICAL_FIXTURES",
                inference=False,
            ),
        )
    finally:
        store.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    run(p.parse_args().output)
