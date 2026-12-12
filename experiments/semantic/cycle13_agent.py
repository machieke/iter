"""Actual Iter main loop against loopback scripted model transport; no hosted calls."""

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from perception.atom_pipeline import role
from perception.joint_grounding import JointPipeline as AtomPipeline
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace, canonical
from perception.storage import SQLiteStore
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_agent import EASYPY

TEXT = "The mechanic repaired the engine. The engine overheated."

CHANNEL = """import json
from pathlib import Path
def receive():
    p=Path("input.json")
    item=json.loads(p.read_text())
    seen=Path("seen.json")
    if seen.exists() and json.loads(seen.read_text()) == item["message_id"]:
        return ""
    seen.write_text(json.dumps(item["message_id"]))
    return item["content"]
def perception_metadata():
    item=json.loads(Path("input.json").read_text())
    return {k:v for k,v in item.items() if k != "content"}
def send(content):
    with Path("responses.jsonl").open("a") as f:
        f.write(json.dumps({"content":content})+"\\n")
"""


def run(root, runtime, dependency):
    root, runtime, dependency = map(
        lambda x: Path(x).resolve(), (root, runtime, dependency)
    )
    repo = Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=False)
    assert (
        subprocess.check_output(
            ["git", "-C", str(dependency), "rev-parse", "HEAD"], text=True
        ).strip()
        == EASYPY
    )
    for folder in ("repos", "channels", "tools", "transformations"):
        (root / folder).mkdir()
    (root / "repos/petta_lib_easypy").symlink_to(dependency, target_is_directory=True)
    for name in ("utils.py", "utils.metta", "tui.py", "perception", "prompt.txt"):
        (root / name).symlink_to(repo / name, target_is_directory=name == "perception")
    for name in ("semantic_atoms.py", "send.py"):
        (root / "tools" / name).symlink_to(repo / "tools" / name)
    (root / "transformations/semantic.py").symlink_to(
        repo / "transformations/semantic.py"
    )
    (root / "channels/fixture.py").write_text(CHANNEL)
    inputs = [
        dict(
            message_id="main-1",
            content=TEXT,
            source_id="alice",
            timestamp="2026-12-11T00:00:01Z",
            conversation_id="main-loop",
        ),
        dict(
            message_id="main-2",
            content="Actually, it belonged to my brother.",
            source_id="alice",
            timestamp="2026-12-11T00:00:02Z",
            conversation_id="main-loop",
        ),
        dict(
            message_id="main-3",
            content="Actually, it belonged to my brother.",
            source_id="bob",
            timestamp="2026-12-11T00:00:03Z",
            conversation_id="main-loop",
        ),
    ]
    inputs = inputs[:1]
    save(root / "input.json", inputs[0])
    socket_path = root / "atoms.sock"
    configuration = root / "config.json"
    save(
        configuration,
        dict(
            schema_version=1,
            database="queue.sqlite3",
            atom_socket=str(socket_path),
            atomspace=dict(
                cycle13=True,
                selection="high-recall",
                span_budget=512,
                relation_policy="lazy",
                selector="none",
                policy="task",
                feedback=True,
                identity_policy="lexical",
                antecedent_limit=16,
            ),
            budget_seconds=20,
            max_operations=32,
            context_output_chars=3500,
            worker_python=str(repo / ".venv-semantic/bin/python"),
        ),
    )
    requests, checkpoints = [], []
    completed = threading.Event()
    errors = []
    with AtomSpace(root / "atoms", runtime) as space:
        with AtomServer(socket_path, space) as server:
            owner = threading.Thread(target=server.serve_forever, daemon=True)
            owner.start()
            pipeline = AtomPipeline(
                space,
                selector="none",
                policy="task",
                identity_policy="lexical",
                antecedent_limit=16,
                span_budget=512,
            )

            class Transport(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    try:
                        payload = json.loads(
                            self.rfile.read(int(self.headers["Content-Length"]))
                        )
                        index = len(requests)
                        requests.append(
                            dict(index=index, path=self.path, payload=payload)
                        )
                        # Three bounded worker dispatches, then ordinary native queries.
                        actions = [
                            "refine",
                            "occurrences",
                            "refine",
                            "selected",
                            "refine",
                            "refine",
                            "refine",
                            "refine",
                            "refine",
                            "frames",
                            "normalized",
                            "pln",
                            "send",
                            "claims",
                            "occurrences",
                            "send",
                        ]
                        if index >= len(actions):
                            completed.set()
                            action = "claims"
                        else:
                            action = actions[index]
                        options = {"conversation_id": "main-loop"}
                        if action in {"occurrences", "selected", "unselected"}:
                            options["message_id"] = "main-1"
                        if index == 2:
                            save(
                                root / "registration-checkpoint.json",
                                dict(
                                    states=pipeline.state("main-1"),
                                    assertions=space.atoms("Assertion"),
                                    referents=space.atoms("Referent"),
                                ),
                            )
                        name, arguments = (
                            "semantic_atoms",
                            dict(action=action, payload=json.dumps(options)),
                        )
                        if action == "pln":
                            event = next(
                                role(c["expression"], "event")
                                for c in pipeline.current_claims("main-loop")
                                if c["expression"][1] == "predicate:overheat"
                            )
                            options["event_id"] = event
                            arguments["payload"] = json.dumps(options)
                        if action == "send":
                            paths = pipeline.contextual_paths("main-loop")
                            claims = pipeline.current_claims("main-loop")
                            checkpoints.append(
                                dict(
                                    index=index,
                                    paths=paths,
                                    claims=claims,
                                    atoms=space.atoms(),
                                )
                            )
                            # Scripted response construction uses observed native results.
                            name, arguments = (
                                "send",
                                dict(
                                    channel="fixture",
                                    content=json.dumps(
                                        dict(
                                            status="attributed observations",
                                            claims=claims,
                                        )
                                    ),
                                ),
                            )
                        response = dict(
                            id="local-" + str(index),
                            object="chat.completion",
                            created=0,
                            model="deterministic-local-fixture",
                            choices=[
                                dict(
                                    index=0,
                                    finish_reason="tool_calls",
                                    message=dict(
                                        role="assistant",
                                        content=None,
                                        tool_calls=[
                                            dict(
                                                id="call-" + str(index),
                                                type="function",
                                                function=dict(
                                                    name=name,
                                                    arguments=json.dumps(arguments),
                                                ),
                                            )
                                        ],
                                    ),
                                )
                            ],
                            usage=dict(
                                prompt_tokens=0, completion_tokens=0, total_tokens=0
                            ),
                        )
                        body = json.dumps(response).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    except Exception as error:
                        errors.append(repr(error))
                        completed.set()
                        self.send_error(500)

            transport = ThreadingHTTPServer(("127.0.0.1", 0), Transport)
            http_thread = threading.Thread(target=transport.serve_forever, daemon=True)
            http_thread.start()
            env = dict(
                os.environ,
                ITER_SEMANTIC_CONFIG=str(configuration),
                ITER_CONVERSATION_ID="main-loop",
                ITER_TUI="0",
                ITER_MAX_CYCLES="16",
                BASE_URL="http://127.0.0.1:" + str(transport.server_port) + "/v1",
                AI_API_KEY="local-fixture",
                LLM_MODEL="deterministic-local-fixture",
                LLM_BACKUP_MODEL="",
                PYTHONPATH=str(repo),
                PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""),
            )
            began = time.perf_counter()
            command = [
                "swipl",
                "-q",
                "-s",
                str(repo / "experiments/semantic/cycle10_main.pl"),
                "--",
                str(runtime),
                str(repo / "iter.metta"),
            ]
            with (root / "main.log").open("w") as log:
                process = subprocess.Popen(
                    command,
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    deadline = time.monotonic() + 240
                    while (
                        not completed.wait(0.1)
                        and process.poll() is None
                        and time.monotonic() < deadline
                    ):
                        pass
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                    transport.shutdown()
                    http_thread.join()
                    server.shutdown()
                    owner.join()
            save(root / "requests.json", requests)
            save(root / "checkpoints.json", checkpoints)
            save(root / "errors.json", errors)
            assert not errors, errors
            assert process.returncode == 0 and len(checkpoints) == 2, (
                len(requests),
                len(checkpoints),
                (root / "main.log").read_text()[-4000:],
            )
            assert all(c["claims"] for c in checkpoints)
            registration = json.loads(
                (root / "registration-checkpoint.json").read_text()
            )
            assert (
                registration["states"]
                and not registration["assertions"]
                and not registration["referents"]
            )
            assert all(r["state"] == "REGISTERED" for r in registration["states"])
            responses = [
                json.loads(line)
                for line in (root / "responses.jsonl").read_text().splitlines()
            ]
            assert len(responses) == 2
            snapshots = [
                r
                for r in requests
                if "PeTTa &iter-perception" in json.dumps(r["payload"])
            ]
            assert snapshots and any(
                "predicate:overheat" in json.dumps(r["payload"]["messages"][0])
                for r in snapshots
            )
            store = SQLiteStore(root / "queue.sqlite3")
            queued = [
                json.loads(r[0])
                for r in store.connection.execute(
                    "SELECT payload FROM messages ORDER BY seq"
                )
            ]
            assert [(r["content"], r["source_id"]) for r in queued] == [
                (r["content"], r["source_id"]) for r in inputs
            ]
            assert store.status() == {"done": 1}, store.status()
            store.close()
            atoms = space.atoms()
    with AtomSpace(root / "atoms", runtime) as restarted:
        assert sorted(map(canonical, atoms)) == sorted(
            map(canonical, restarted.atoms())
        )
        assert (
            AtomPipeline(restarted).contextual_paths("main-loop")
            == checkpoints[-1]["paths"]
        )
    receipt = dict(
        status="PASS",
        actual_entrypoint="iter.metta !(main)",
        entrypoint_sha256=sha(repo / "iter.metta"),
        model_transport="loopback scripted OpenAI-compatible responses, no live generative quality",
        paid_calls=0,
        command=command,
        controlled_shutdown="Normal main return after 16 cycles via opt-in ITER_MAX_CYCLES",
        main_exit_code=process.returncode,
        request_count=len(requests),
        context_injected_requests=len(snapshots),
        seconds=time.perf_counter() - began,
        inputs=inputs,
        checkpoints=checkpoints,
        responses=responses,
        restart_exact=True,
        registered_before_interpretation=True,
        sender_isolation="Separate native scenario and test suite",
        original_channel_text_preserved=True,
        peTTa_runtime_revision=subprocess.check_output(
            ["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True
        ).strip(),
        easypy_revision=EASYPY,
    )
    save(root / "receipt.json", receipt)
    print(
        json.dumps(
            {
                k: v
                for k, v in receipt.items()
                if k not in {"checkpoints", "inputs", "responses"}
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    p.add_argument(
        "--dependency", default=".semantic/cycle-9/agent-runtime/repos/petta_lib_easypy"
    )
    a = p.parse_args()
    run(a.root, a.runtime, a.dependency)
