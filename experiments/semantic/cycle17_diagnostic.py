"""One bounded, common native/helper cost diagnostic, with full retained failures."""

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
from perception.integrated_profile import read_profile
from perception.integrated_runtime import enqueue
from perception.storage import SQLiteStore
from .cycle14_runtime import REPO, RUNTIME, TEXT, semantic
from .cycle17_common import configuration, PROFILE, source_hashes
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(root, trace_enabled):
    root = Path(root).resolve()
    root.mkdir(exist_ok=False)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])
    began = time.monotonic()
    deadline = began + 550
    cfg = configuration(root)
    cfg["worker_lifetime_seconds"] = 600
    if not trace_enabled:
        cfg.pop("trace_path", None)
    save(root / "config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    env = dict(
        os.environ, PYTHONPATH=str(REPO), ITER_SEMANTIC_CONFIG=str(root / "config.json")
    )
    if trace_enabled:
        os.environ["ITER_NATIVE_TRACE"] = str(root / "native-trace.jsonl")
        env["ITER_NATIVE_TRACE"] = os.environ["ITER_NATIVE_TRACE"]
    else:
        os.environ.pop("ITER_NATIVE_TRACE", None)
        env.pop("ITER_NATIVE_TRACE", None)
    load = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time\ne=time.monotonic()+580\nx=1\nwhile time.monotonic()<e:x=(x*1664525+1013904223)%4294967296",
            ]
        )
        for _ in range(2)
    ]
    warm = (
        TEXT
        + " "
        + " ".join(
            f"Technician {i} inspected pump {i} beside engine {i}." for i in range(24)
        )
    )
    inputs = [
        Message("warmup", "fixture", "runtime", "2026-12-15T00:00:00Z", warm, "warmup"),
        Message(
            "main-1", "fixture", "alice", "2026-12-15T00:00:01Z", TEXT, "main-loop"
        ),
    ]
    save(root / "inputs-before-ingress.json", [m.__dict__ for m in inputs])
    result = dict(
        trace_enabled=trace_enabled,
        affinity=sorted(os.sched_getaffinity(0)),
        source_hashes=source_hashes(),
        input_sha256=sha(root / "inputs-before-ingress.json"),
        jobs=[],
        helpers=[],
        status="INCOMPLETE",
        os_cache="uncontrolled; pinned shared local assets",
    )
    worker = None
    try:
        with AtomSpace(root / "native", RUNTIME) as space:
            with AtomServer(cfg["atom_socket"], space) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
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
                            env=env,
                            cwd=REPO,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                        while not read_profile(space):
                            if worker.poll() is not None or time.monotonic() > deadline:
                                raise TimeoutError("worker readiness")
                            time.sleep(0.05)
                        assert read_profile(space)["id"] == PROFILE
                        result["ready_seconds"] = time.monotonic() - began
                        for message in inputs:
                            start = time.monotonic()
                            enqueue(cfg, message)
                            while True:
                                queue = SQLiteStore(cfg["database"])
                                job = queue.connection.execute(
                                    "SELECT status,error FROM jobs WHERE message_id=?",
                                    (message.message_id,),
                                ).fetchone()
                                queue.close()
                                if job and job["status"] in {
                                    "done",
                                    "failed",
                                    "cancelled",
                                }:
                                    break
                                if (
                                    worker.poll() is not None
                                    or time.monotonic() > deadline
                                ):
                                    raise TimeoutError("diagnostic work deadline")
                                time.sleep(0.05)
                            result["jobs"].append(
                                dict(
                                    message=message.message_id,
                                    seconds=time.monotonic() - start,
                                    **dict(job),
                                )
                            )
                            if job["status"] != "done":
                                raise RuntimeError(dict(job))
                        atoms = space.atoms()
                        save(root / "atoms.json", atoms)
                        save(root / "semantic-atoms.json", semantic(atoms))
                        result["semantic_sha256"] = sha(root / "semantic-atoms.json")
                finally:
                    if worker:
                        worker.terminate()
                        try:
                            worker.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            worker.kill()
                            worker.wait()
                    server.shutdown()
                    thread.join()
        fixture = root / "helper.py"
        fixture.write_text(
            'DESCRIPTION="diagnostic"\ndef run(value=None):return value\n'
        )
        for action in ["__description__", "__tool_metadata__", "run"]:
            payload = root / (action + ".input.json")
            out = root / (action + ".output.json")
            save(
                payload,
                dict(
                    args=[], kwargs={} if action != "run" else dict(value="unchanged")
                ),
            )
            start = time.monotonic()
            proc = subprocess.run(
                [
                    "/usr/bin/python3",
                    str(REPO / "utils.py"),
                    "--invoke",
                    str(fixture),
                    action,
                    str(out),
                    str(payload),
                ],
                env=env,
                timeout=5,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            result["helpers"].append(
                dict(
                    action=action,
                    seconds=time.monotonic() - start,
                    exit_code=proc.returncode,
                    result=json.loads(out.read_text()) if out.exists() else None,
                )
            )
        result["status"] = "PASS"
    except Exception as error:
        result["error"] = repr(error)
        raise
    finally:
        for process in load:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
        result["seconds"] = time.monotonic() - began
        save(root / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    run(args.root, args.trace)
