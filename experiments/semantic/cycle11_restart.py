"""Restart the actual main loop from preserved experience and the native journal."""

import argparse
import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from perception.composition import (
    CompositionalPipeline as AtomPipeline,
    native_frames,
    normalized_graph,
)
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace, canonical
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(source, output, runtime):
    source, output, runtime = map(
        lambda p: Path(p).resolve(), (source, output, runtime)
    )
    if output.exists():
        raise FileExistsError("Immutable restart directory exists")
    shutil.copytree(
        source, output, symlinks=True, ignore=shutil.ignore_patterns("*.sock", "core")
    )
    # All prior source artifacts remain untouched; new captures have distinct names.
    config = json.loads((output / "config.json").read_text())
    config["atom_socket"] = str(output / "atoms.sock")
    save(output / "config.json", config)
    previous = json.loads((source / "receipt.json").read_text())
    expected = previous["checkpoints"][-1]["paths"]
    initial_experience = json.loads((output / "experience.json").read_text())
    requests = []
    repo = Path(__file__).resolve().parents[2]
    with AtomSpace(output / "atoms", runtime) as space:
        before = sorted(space.atoms(), key=canonical)
        assert AtomPipeline(space).contextual_paths("main-loop") == expected
        with AtomServer(output / "atoms.sock", space) as server:
            owner = threading.Thread(target=server.serve_forever, daemon=True)
            owner.start()

            class Transport(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    payload = json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    )
                    index = len(requests)
                    requests.append(payload)
                    action = ("paths", "frames", "normalized")[index]
                    response = dict(
                        id="restart-" + str(index),
                        object="chat.completion",
                        created=0,
                        model="local-restart",
                        choices=[
                            dict(
                                index=0,
                                finish_reason="tool_calls",
                                message=dict(
                                    role="assistant",
                                    content=None,
                                    tool_calls=[
                                        dict(
                                            id="restart-call-" + str(index),
                                            type="function",
                                            function=dict(
                                                name="semantic_atoms",
                                                arguments=json.dumps(
                                                    dict(
                                                        action=action,
                                                        payload='{"conversation_id":"main-loop"}',
                                                    )
                                                ),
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

            transport = ThreadingHTTPServer(("127.0.0.1", 0), Transport)
            thread = threading.Thread(target=transport.serve_forever, daemon=True)
            thread.start()
            env = dict(
                os.environ,
                ITER_SEMANTIC_CONFIG=str(output / "config.json"),
                ITER_CONVERSATION_ID="main-loop",
                ITER_TUI="0",
                ITER_MAX_CYCLES="3",
                BASE_URL="http://127.0.0.1:" + str(transport.server_port) + "/v1",
                AI_API_KEY="local-fixture",
                LLM_MODEL="local-restart",
                LLM_BACKUP_MODEL="",
                PYTHONPATH=str(repo),
                PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""),
            )
            command = [
                "swipl",
                "-q",
                "-s",
                str(repo / "experiments/semantic/cycle10_main.pl"),
                "--",
                str(runtime),
                str(repo / "iter.metta"),
            ]
            try:
                with (output / "restart-main.log").open("w") as log:
                    result = subprocess.run(
                        command,
                        cwd=output,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=90,
                    )
            finally:
                transport.shutdown()
                thread.join()
                server.shutdown()
                owner.join()
            assert result.returncode == 0 and len(requests) == 3
            experience = json.loads((output / "experience.json").read_text())
            tool_messages = [
                m
                for m in experience
                if m.get("role") == "tool"
                and m.get("tool_call_id", "").startswith("restart-call-")
            ]
            assert len(tool_messages) == 3
            first = tool_messages[0]["content"]
            decoded = json.loads(first[first.index("{") :])
            assert decoded["result"] == expected
            for item, expected_value in zip(
                tool_messages[1:],
                [
                    native_frames(space, "main-loop")[:1],
                    normalized_graph(space, "main-loop"),
                ],
            ):
                content = item["content"]
                assert (
                    json.loads(content[content.index("{") :])["result"]
                    == expected_value
                )
            assert initial_experience and any(
                m.get("role") == "assistant" for m in requests[0]["messages"]
            )
            assert sorted(space.atoms(), key=canonical) == before
    save(output / "restart-requests.json", requests)
    receipt = dict(
        status="PASS",
        main_exit_code=result.returncode,
        real_main_cycles=3,
        loaded_experience_messages=len(initial_experience),
        new_tool_messages=tool_messages,
        native_paths=expected,
        native_state_unchanged=True,
        source_main_receipt_sha256=sha(source / "receipt.json"),
        entrypoint_sha256=sha(repo / "iter.metta"),
        model_transport="Deterministic loopback, no live model quality or paid calls",
    )
    save(output / "restart-receipt.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=".semantic/cycle-11/fresh-main")
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.source, a.output, a.runtime)
