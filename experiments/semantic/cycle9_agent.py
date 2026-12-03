"""Actual Iter MeTTa channel -> queue -> worker -> PeTTa -> agent tool receipt."""

import argparse
import asyncio
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from perception.atom_pipeline import AtomPipeline, role
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace
from perception.storage import SQLiteStore
from perception.worker import run_worker
from .cycle4_corpus import save
from .cycle8_corpus import sha

EASYPY = "acf15c3fac8aaac573cb9cb1b570313fde5fd9a9"
TEXT = "My Jaguar was overheating yesterday, so I took it to the garage."


def run(root, runtime, dependency):
    root, runtime, dependency = (
        Path(root).resolve(),
        Path(runtime).resolve(),
        Path(dependency).resolve(),
    )
    repo = Path(__file__).resolve().parents[2]
    if root.exists():
        raise FileExistsError("Immutable agent receipt directory exists")
    root.mkdir(parents=True)
    if (
        subprocess.check_output(
            ["git", "-C", str(dependency), "rev-parse", "HEAD"], text=True
        ).strip()
        != EASYPY
    ):
        raise ValueError("Pinned Python bridge required")
    (root / "repos").mkdir()
    (root / "repos/petta_lib_easypy").symlink_to(dependency, target_is_directory=True)
    for name in ("utils.py", "tui.py", "perception"):
        (root / name).symlink_to(
            repo / name, target_is_directory=(name == "perception")
        )
    (root / "channels").mkdir()
    channel = root / "channels/fixture.py"
    channel.write_text("def receive():\n    return " + repr(TEXT) + "\n")
    configuration = root / "config.json"
    socket_path = root / "atoms.sock"
    save(
        configuration,
        dict(
            schema_version=1,
            database="queue.sqlite3",
            atom_socket=str(socket_path),
            atomspace=dict(policy="priority", feedback=True),
            budget_seconds=30,
            max_operations=2,
        ),
    )
    env = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str(configuration),
        ITER_CONVERSATION_ID="agent-fixture",
        ITER_TUI="0",
        PYTHONPATH=str(repo),
        PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""),
    )

    def invoke(mode, target, arguments="{}"):
        started = time.perf_counter()
        command = [
            "swipl",
            "-q",
            "-s",
            str(repo / "experiments/semantic/cycle9_agent_bridge.pl"),
            "--",
            str(runtime),
            str(repo / "utils.metta"),
            mode,
            str(target),
            arguments,
        ]
        result = subprocess.run(
            command, cwd=root, env=env, capture_output=True, text=True, timeout=60
        )
        save(
            root / (mode + "-process.json"),
            dict(
                command=command,
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                seconds=time.perf_counter() - started,
            ),
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)

    with (
        AtomSpace(root / "atoms", runtime) as space,
        AtomServer(socket_path, space) as server,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            received = invoke("receive", channel)
            assert received["result"] == "[fixture] " + TEXT, received
            store = SQLiteStore(root / "queue.sqlite3")
            queued = store.connection.execute("SELECT payload FROM messages").fetchall()
            assert len(queued) == 1 and json.loads(queued[0][0])["content"] == TEXT
            stages = []
            began = time.perf_counter()
            for attempt in range(3):
                asyncio.run(run_worker(str(configuration), once=True))
                stages.append(
                    dict(
                        attempt=attempt,
                        status=store.status(),
                        completed_stage=AtomPipeline(space).completed_stage(
                            json.loads(queued[0][0])["message_id"]
                        ),
                    )
                )
            assert store.status() == {"done": 1}
            assert [r["completed_stage"] for r in stages] == [1, 3, 4]
            worker_seconds = time.perf_counter() - began
            response = invoke(
                "tool",
                repo / "tools/semantic_atoms.py",
                json.dumps(
                    dict(action="claims", payload='{"conversation_id":"agent-fixture"}')
                ),
            )
            answer = json.loads(response["result"])
            assert answer["result"] == AtomPipeline(space).current_claims(
                "agent-fixture"
            )
            assert {c["expression"][1] for c in answer["result"]} >= {
                "predicate:owns",
                "predicate:overheat",
                "predicate:visit",
            }
            event = next(
                role(c["expression"], "event")
                for c in answer["result"]
                if c["expression"][1] == "predicate:overheat"
            )
            pln = space.pln("agent-fixture", event)
            assert pln["premises"] == 1 and pln["confidence"] > 0
            receipt = dict(
                status="PASS",
                actual_iter_metta_functions=["receive_channel", "invoke_tool"],
                channel=received,
                original_channel_text=TEXT,
                queue_records=len(queued),
                worker_stages=stages,
                worker_seconds=worker_seconds,
                tool=response,
                actual_atoms=space.atoms(),
                actual_pln=pln,
                source_hashes={
                    name: sha(repo / name)
                    for name in (
                        "utils.metta",
                        "utils.py",
                        "perception/worker.py",
                        "perception/atom_worker.py",
                        "tools/semantic_atoms.py",
                    )
                },
                easypy_revision=EASYPY,
                no_llm_call=True,
                semantic_authority="one native PeTTa process exposed through a local Unix socket",
            )
            save(root / "receipt.json", receipt)
            print(
                json.dumps(
                    {
                        k: receipt[k]
                        for k in (
                            "status",
                            "actual_iter_metta_functions",
                            "worker_stages",
                            "worker_seconds",
                            "easypy_revision",
                        )
                    }
                )
            )
            store.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    parser.add_argument(
        "--dependency", default=".semantic/cycle-9/agent-runtime/repos/petta_lib_easypy"
    )
    args = parser.parse_args()
    run(args.root, args.runtime, args.dependency)
