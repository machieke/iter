"""Selected persistent-worker pilot, native parity and process-cost measurements."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace, canonical
from perception.contracts import Message
from perception.integrated_profile import read_profile, build_pipeline, publish_profile
from perception.integrated_runtime import enqueue, NativeReadback
from perception.storage import SQLiteStore
from perception.scheduling import Budget
from perception.atom_pipeline import seed_atoms
from .cycle4_corpus import save

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / ".semantic/cycle-14"
RUNTIME = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")
TEXT = "The mechanic repaired the engine. The engine overheated."


def configuration(root, profile=None):
    root = Path(root).resolve()
    return dict(
        schema_version=1,
        database=str(root / "queue.sqlite3"),
        atom_socket=str(root / "atoms.sock"),
        atomspace=dict(cycle14=True),
        integrated_profile=str(
            profile
            or REPO / "docs/semantic-perception/cycle-14-integrated-reference.json"
        ),
        encoder_output=str(ROOT / "runtime-views"),
        resource_root=str(ROOT),
        budget_seconds=20,
        max_operations=32,
        context_output_chars=3500,
        worker_python=str(REPO / ".venv-semantic/bin/python"),
        trace_path=str(root / "trace.jsonl"),
        max_pending=64,
        max_message_chars=12000,
        worker_lifetime_seconds=1800,
        _directory=str(root),
    )


def semantic(atoms):
    return sorted(
        canonical(a)
        for a in atoms
        if a[0] != "Delta" and not (a[0] == "Proposal" and a[2] == "OPERATION_COST")
    )


def pilot(root, profile=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = configuration(root, profile=profile)
    save(
        root / "config.json", {k: v for k, v in config.items() if not k.startswith("_")}
    )
    message = Message(
        "pilot-1", "fixture", "alice", "2026-12-14T00:00:00Z", TEXT, "pilot", {}
    )
    began = time.monotonic()
    with AtomSpace(root / "runtime-native", RUNTIME) as space:
        with AtomServer(config["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            with (root / "worker.log").open("w") as log:
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "perception",
                        "worker",
                        "--config",
                        str(root / "config.json"),
                    ],
                    cwd=root,
                    env=dict(os.environ, PYTHONPATH=str(REPO)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    deadline = time.monotonic() + 120
                    while not read_profile(space):
                        if worker.poll() is not None:
                            raise RuntimeError(
                                "Worker startup exited: "
                                + (root / "worker.log").read_text()[-2000:]
                            )
                        if time.monotonic() > deadline:
                            raise TimeoutError("Startup pilot")
                        time.sleep(0.1)
                    ready = time.monotonic() - began
                    enqueue(config, message)
                    deadline = time.monotonic() + 420
                    while True:
                        store = SQLiteStore(config["database"])
                        status = store.status()
                        store.close()
                        if status == {"done": 1}:
                            break
                        if (
                            any(k in status for k in ["failed", "cancelled"])
                            or worker.poll() is not None
                        ):
                            raise RuntimeError(
                                "Worker failed: "
                                + str(status)
                                + " "
                                + (root / "worker.log").read_text()[-2000:]
                            )
                        if time.monotonic() > deadline:
                            raise TimeoutError("Pilot batch drain")
                        time.sleep(0.1)
                    actual = space.atoms()
                    claims = NativeReadback(space).current_claims("pilot")
                    save(root / "runtime-atoms.json", actual)
                finally:
                    worker.terminate()
                    worker.wait(timeout=15)
                    server.shutdown()
                    thread.join()
    complete = time.monotonic() - began
    with AtomSpace(root / "offline-native", RUNTIME) as space:
        p, profile = build_pipeline(space, config)
        publish_profile(space, profile)
        space.apply("contextual-seeds-v1", seed_atoms())
        p.run(message, Budget(420, 10000))
        expected = space.atoms()
        save(root / "offline-atoms.json", expected)
        a, b = set(semantic(actual)), set(semantic(expected))
        save(
            root / "parity-difference.json",
            dict(runtime_only=sorted(a - b), offline_only=sorted(b - a)),
        )
        result = dict(
            status="PASS" if a == b else "FAIL_PARITY",
            profile_id=profile["id"],
            startup_seconds=ready,
            completion_seconds=complete,
            claims=len(claims),
            runtime_atoms=len(actual),
            offline_atoms=len(expected),
            parity=a == b,
            fresh_offline_forwards=p.encoder.forward_calls,
            scope="Actual persistent configured worker versus same integrated native offline profile; main-loop matrix follows pilot",
        )
        save(root / "results.json", result)
        print(json.dumps(result), flush=True)
        assert a == b, result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--profile")
    a = p.parse_args()
    pilot(a.root, a.profile)
