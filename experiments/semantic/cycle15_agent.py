"""Targeted actual-main trials with charged warmup and structured answer checks."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace, canonical
from perception.atom_pipeline import role
from perception.native_answers import answers
from perception.role_decisions import unpack_hypothesis
from perception.integrated_profile import read_profile
from perception.integrated_runtime import NativeReadback, enqueue, tool
from perception.contracts import Message
from perception.storage import SQLiteStore
from .cycle13_agent import CHANNEL
from .cycle15_runtime import (
    configuration,
    REPO,
    RUNTIME,
    TEXT,
    check,
    main_expectations,
)
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_agent import EASYPY

DEPENDENCY = REPO / ".semantic/cycle-9/agent-runtime/repos/petta_lib_easypy"


def run(
    root,
    load="loaded",
    warm=False,
    scenario="ordinary",
    profile=None,
    batch_seconds=240,
):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))[-4:]
    os.sched_setaffinity(0, cpus)
    start = time.monotonic()
    background = []
    if load == "loaded":
        for _ in range(2):
            background.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import time\nend=time.monotonic()+300\nx=1\nwhile time.monotonic()<end:x=(x*1664525+1013904223)%4294967296",
                    ]
                )
            )
    for folder in ["repos", "channels", "tools", "transformations"]:
        (root / folder).mkdir()
    (root / "repos/petta_lib_easypy").symlink_to(DEPENDENCY, target_is_directory=True)
    for name in ["utils.py", "utils.metta", "tui.py", "perception", "prompt.txt"]:
        (root / name).symlink_to(REPO / name, target_is_directory=name == "perception")
    for name in ["semantic_atoms.py", "send.py"]:
        (root / "tools" / name).symlink_to(REPO / "tools" / name)
    (root / "transformations/semantic.py").symlink_to(
        REPO / "transformations/semantic.py"
    )
    (root / "channels/fixture.py").write_text(CHANNEL)
    config = configuration(root, profile=profile)
    config["worker_lifetime_seconds"] = 600
    save(
        root / "config.json", {k: v for k, v in config.items() if not k.startswith("_")}
    )
    env = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str(root / "config.json"),
        ITER_CONVERSATION_ID="main-loop",
        ITER_TUI="0",
        ITER_MAX_CYCLES="10",
        AI_API_KEY="local-fixture",
        LLM_MODEL="deterministic-local-fixture",
        LLM_BACKUP_MODEL="",
        PYTHONPATH=str(REPO),
        PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""),
        ITER_DYNAMIC_TRACE=str(root / "dynamic-trace.jsonl"),
    )
    inputs = [
        dict(
            message_id="main-1",
            content=TEXT,
            source_id="alice",
            timestamp="2026-12-14T00:00:01Z",
            conversation_id="main-loop",
        )
    ]
    if scenario == "correction":
        inputs[0]["content"] += " " + " ".join(
            f"Technician {i} inspected pump {i} beside engine {i}." for i in range(24)
        )
    if scenario in {"multiturn", "correction"}:
        inputs.append(
            dict(
                message_id="main-2",
                content="Alice inspected the engine. She repaired the pump.",
                source_id="alice",
                timestamp="2026-12-14T00:00:02Z",
                conversation_id="main-loop",
                provenance={"withdraws_message_id": "main-1"}
                if scenario == "correction"
                else {},
            )
        )
    save(root / "input.json", inputs[0])
    requests = []
    errors = []
    checkpoints = []
    workers = []
    worker_logs = []
    first_useful = None
    startup = None
    queue_final = {}
    exitcode = None
    profile_id = None
    stamps = {"trial_started": start}
    structured = []
    deliveries = []
    first_native = None
    first_delivered = None
    latest_delivered = None
    complete_at = None

    def start_worker():
        log = (root / f"worker-{len(workers)}.log").open("w")
        worker_logs.append(log)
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
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        workers.append(worker)
        return worker

    with AtomSpace(root / "native", RUNTIME) as space:
        with AtomServer(config["atom_socket"], space) as server:
            owner = threading.Thread(target=server.serve_forever, daemon=True)
            owner.start()
            try:
                start_worker()
                deadline = start + batch_seconds
                while not read_profile(space):
                    if workers[-1].poll() is not None:
                        raise RuntimeError("Worker startup failed")
                    if time.monotonic() > deadline:
                        raise TimeoutError("Startup exceeded batch deadline")
                    time.sleep(0.05)
                profile_id = read_profile(space)["id"]
                startup = time.monotonic() - start
                stamps["worker_ready"] = time.monotonic()
                if warm:
                    stamps["warmup_admission_started"] = time.monotonic()
                    enqueue(
                        config,
                        Message(
                            "warmup",
                            "fixture",
                            "runtime",
                            "2026-12-14T00:00:00Z",
                            inputs[0]["content"],
                            "warmup",
                            {},
                        ),
                    )
                    stamps["warmup_durable_admission"] = time.monotonic()
                    while True:
                        store = SQLiteStore(config["database"])
                        status = store.status()
                        store.close()
                        if status == {"done": 1}:
                            break
                        if "failed" in status or time.monotonic() > deadline:
                            raise RuntimeError("Warmup failed")
                        time.sleep(0.05)
                    stamps["warmup_completed"] = time.monotonic()
                read = NativeReadback(space)

                class Transport(BaseHTTPRequestHandler):
                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        nonlocal \
                            first_useful, \
                            first_native, \
                            first_delivered, \
                            latest_delivered
                        try:
                            payload = json.loads(
                                self.rfile.read(int(self.headers["Content-Length"]))
                            )
                            index = len(requests)
                            requests.append(
                                dict(
                                    index=index,
                                    monotonic=time.monotonic(),
                                    payload=payload,
                                )
                            )
                            # Exactly one charged native probe per real tool checkpoint.
                            probe_start = time.monotonic()
                            try:
                                native = tool(
                                    config,
                                    "answers",
                                    dict(conversation_id="main-loop"),
                                    time.monotonic() + 4,
                                )
                            except (TimeoutError, ConnectionError, OSError) as error:
                                native = dict(
                                    status="UNAVAILABLE_PROBE",
                                    error=repr(error),
                                    result={"answers": []},
                                )
                            visible_correction = any(
                                r[0] == "main-2"
                                for r in native.get("source_profiles", {}).get(
                                    "records", []
                                )
                            )
                            specs = main_expectations(
                                "correction"
                                if scenario == "correction" and visible_correction
                                else "ordinary"
                            )
                            correctness = check(native, specs)
                            final_prefix = (
                                scenario != "correction" or visible_correction
                            )
                            structured.append(
                                dict(
                                    index=index,
                                    monotonic=time.monotonic(),
                                    seconds=time.monotonic() - probe_start,
                                    prefix="main-2" if visible_correction else "main-1",
                                    check=correctness,
                                )
                            )
                            if (
                                correctness["correct"]
                                and final_prefix
                                and first_native is None
                            ):
                                first_native = time.monotonic() - start
                            for item in payload.get("messages", []):
                                if item.get("role") != "tool":
                                    continue
                                content = str(item.get("content", ""))
                                try:
                                    delivered = json.loads(
                                        content[content.index("{") :]
                                    )
                                except (ValueError, TypeError):
                                    continue
                                if (
                                    not isinstance(delivered, dict)
                                    or not isinstance(delivered.get("result"), dict)
                                    or delivered["result"].get("contract")
                                    != "native-answers-v15"
                                ):
                                    continue
                                latest_delivered = delivered
                                test = check(delivered, specs)
                                deliveries.append(
                                    dict(
                                        index=index,
                                        call=item.get("tool_call_id"),
                                        monotonic=time.monotonic(),
                                        check=test,
                                        prefix="main-2"
                                        if visible_correction
                                        else "main-1",
                                    )
                                )
                                if (
                                    test["correct"]
                                    and final_prefix
                                    and first_delivered is None
                                ):
                                    first_delivered = time.monotonic() - start
                            if index == 0 and len(inputs) > 1:
                                save(root / "input.json", inputs[1])
                            if scenario == "restart" and index == 0:
                                queue = SQLiteStore(config["database"])
                                checkpoints.append(
                                    dict(
                                        index=index,
                                        phase="worker_restart",
                                        queue=queue.status(),
                                        monotonic=time.monotonic(),
                                    )
                                )
                                queue.close()
                                workers[-1].terminate()
                                workers[-1].wait(timeout=10)
                                start_worker()
                            actions = [
                                "refine",
                                "jobs",
                                "selected",
                                "refine",
                                "answers",
                                "pln",
                                "answers",
                                "send",
                                "jobs",
                                "send",
                            ]
                            action = actions[min(index, 9)]
                            options = {"conversation_id": "main-loop"}
                            if action == "selected":
                                options["message_id"] = "main-1"
                            if action == "pln":
                                events = [
                                    role(c["expression"], "event")
                                    for c in read.current_claims("main-loop")
                                    if c["expression"][1] == "predicate:overheat"
                                ]
                                if events:
                                    options["event_id"] = events[0]
                                else:
                                    action = "answers"
                            name = "semantic_atoms"
                            arguments = dict(action=action, payload=json.dumps(options))
                            if action == "send":
                                claims = read.current_claims("main-loop")
                                checkpoints.append(
                                    dict(
                                        index=index,
                                        claims=claims,
                                        monotonic=time.monotonic(),
                                    )
                                )
                                name = "send"
                                arguments = dict(
                                    channel="fixture",
                                    content=json.dumps(
                                        latest_delivered
                                        or dict(status="PENDING_STRUCTURED_ANSWER")
                                    ),
                                )
                            for msg in payload.get("messages", []):
                                if (
                                    msg.get("role") == "tool"
                                    and "predicate:" in str(msg.get("content"))
                                    and (
                                        '"Assertion"' in str(msg.get("content"))
                                        or '"expression"' in str(msg.get("content"))
                                    )
                                ):
                                    if first_useful is None:
                                        first_useful = time.monotonic() - start
                            response = dict(
                                id="local-" + str(index),
                                object="chat.completion",
                                created=0,
                                model="local-fixture",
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
                            self.send_error(500)

                transport = ThreadingHTTPServer(("127.0.0.1", 0), Transport)
                http = threading.Thread(target=transport.serve_forever, daemon=True)
                http.start()
                env["BASE_URL"] = (
                    "http://127.0.0.1:" + str(transport.server_port) + "/v1"
                )
                command = [
                    "swipl",
                    "-q",
                    "-s",
                    str(REPO / "experiments/semantic/cycle10_main.pl"),
                    "--",
                    str(RUNTIME),
                    str(REPO / "iter.metta"),
                ]
                try:
                    stamps["main_launch"] = time.monotonic()
                    with (root / "main.log").open("w") as log:
                        main = subprocess.Popen(
                            command,
                            cwd=root,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        try:
                            exitcode = main.wait(
                                timeout=max(1, deadline - time.monotonic())
                            )
                        except subprocess.TimeoutExpired:
                            os.killpg(main.pid, signal.SIGTERM)
                            main.wait(timeout=10)
                            errors.append("Main batch deadline")
                    stamps["main_exit"] = time.monotonic()
                    jobs = []
                    while True:
                        store = SQLiteStore(config["database"])
                        queue_final = store.status()
                        jobs = [
                            dict(r)
                            for r in store.connection.execute(
                                "SELECT message_id,status,error FROM jobs"
                            )
                        ]
                        store.close()
                        if (
                            not any(k in queue_final for k in ["running", "pending"])
                            or time.monotonic() >= deadline
                        ):
                            break
                        time.sleep(0.05)
                    save(root / "jobs.json", jobs)
                    complete_at = time.monotonic()
                    stamps["native_terminal_check"] = complete_at
                finally:
                    transport.shutdown()
                    http.join()
                atoms = space.atoms()
                occurrences = {a[1]: a for a in atoms if a[0] == "Occurrence"}
                role_hypotheses = [
                    p
                    for p in atoms
                    if p[0] == "Proposal" and p[2] == "ROLE_ASSIGNMENTS_V15"
                ]
                hypothesis_source_binding = all(
                    occurrences[oid][2] == p[3]
                    for p in role_hypotheses
                    for frame in unpack_hypothesis(p[4])["frames"]
                    for ids in frame["occurrence_ids"]
                    for oid in ids
                )
                claims = read.current_claims("main-loop")
                final_structured = answers(space, "main-loop")
                save(root / "atoms.json", atoms)
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.terminate()
                    worker.wait(timeout=15)
                for log in worker_logs:
                    log.close()
                server.shutdown()
                owner.join()
                for process in background:
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=10)
    with AtomSpace(root / "native", RUNTIME) as restarted:
        restart = sorted(map(canonical, atoms)) == sorted(
            map(canonical, restarted.atoms())
        )
    text = (root / "main.log").read_text()
    calls = [
        json.loads(line)
        for line in (root / "dynamic-trace.jsonl").read_text().splitlines()
    ]
    tool_calls = [c for c in calls if c["function"] == "run" and "/tools/" in c["path"]]
    misses = text.count("TIMEOUT after 5s")
    pending = queue_final.get("running", 0) + queue_final.get("pending", 0)
    failed = queue_final.get("failed", 0)
    responses = {}
    for request in requests:
        for item in request["payload"].get("messages", []):
            if item.get("role") == "tool":
                responses[item.get("tool_call_id", str(len(responses)))] = item.get(
                    "content", ""
                )
    unavailable = sum("UNAVAILABLE_" in str(value) for value in responses.values())
    expected_predicates = (
        {"predicate:repair", "predicate:inspect"}
        if scenario == "correction"
        else {"predicate:repair", "predicate:overheat"}
    )
    if scenario == "multiturn":
        expected_predicates.add("predicate:inspect")
    quality_exact = expected_predicates == {c["expression"][1] for c in claims}
    if scenario == "correction":
        quality_exact = quality_exact and all(
            c["assertion"][2] == "main-2" for c in claims
        )
    expected = {
        item["message_id"]: "cancelled"
        if scenario == "correction" and item["message_id"] == "main-1"
        else "done"
        for item in inputs
    }
    if warm:
        expected["warmup"] = "done"
    terminal_exact = {j["message_id"]: j["status"] for j in jobs} == expected
    native_trace = [
        json.loads(line) for line in (root / "trace.jsonl").read_text().splitlines()
    ]
    corrections = [r for r in native_trace if r["phase"] == "correction_ingress"]
    correction_in_flight = scenario != "correction" or any(
        r["prior_status"] == "running" for r in corrections
    )
    arrivals = [
        r["monotonic"]
        for r in native_trace
        if r["phase"] == "ingress" and r.get("message", "").startswith("main-")
    ]
    first_after_ingress = (
        start + first_useful - min(arrivals)
        if first_useful is not None and arrivals
        else None
    )
    result = dict(
        status="PASS"
        if exitcode == 0
        and not errors
        and not misses
        and not pending
        and not failed
        and not unavailable
        and all(c["ok"] and c["seconds"] < 5 for c in tool_calls)
        and len(tool_calls) == 10
        and complete_at is not None
        and complete_at - start <= batch_seconds
        and terminal_exact
        and correction_in_flight
        and claims
        and restart
        else "FAIL",
        profile_id=profile_id,
        structured_answer_contract="native-answers-v15",
        role_hypothesis_source_binding_exact=hypothesis_source_binding,
        role_hypothesis_count=len(role_hypotheses),
        structured_answer_check=check(final_structured, main_expectations(scenario)),
        first_native_correct_seconds=first_native,
        first_delivered_correct_seconds=first_delivered,
        native_complete_seconds=complete_at - start if complete_at else None,
        stamps={k: v - start for k, v in stamps.items()},
        native_probe_schedule="One complete native query at each of ten existing transport/tool checkpoints; charged overhead",
        native_probe_seconds=sum(p["seconds"] for p in structured),
        load=load,
        warm=warm,
        scenario=scenario,
        cpus=cpus,
        background_cpu_processes=len(background),
        startup_seconds=startup,
        seconds=time.monotonic() - start,
        batch_budget_seconds=batch_seconds,
        first_useful_supported_query_seconds=first_useful,
        first_useful_after_ingress_seconds=first_after_ingress,
        tool_calls=len(tool_calls),
        tool_deadline_misses=misses,
        unexpected_unavailability=unavailable,
        legacy_predicate_set_quality_exact=quality_exact,
        expected_predicates=sorted(expected_predicates),
        response_count=len(responses),
        tool_seconds=[c["seconds"] for c in tool_calls],
        all_dynamic_calls=len(calls),
        queue=queue_final,
        expected_terminal=expected,
        terminal_exact=terminal_exact,
        correction_in_flight=correction_in_flight,
        job_receipts=jobs,
        message_characters=[len(i["content"]) for i in inputs],
        native_trace_records=len(native_trace),
        claims=len(claims),
        restart_exact=restart,
        main_exit_code=exitcode,
        errors=errors,
        actual_entrypoint="iter.metta !(main)",
        scripted_transport=True,
        live_generative_quality=False,
        entrypoint_sha256=sha(REPO / "iter.metta"),
        runtime_revision=subprocess.check_output(
            ["git", "-C", str(RUNTIME), "rev-parse", "HEAD"], text=True
        ).strip(),
        easypy_revision=EASYPY,
        cache_scope="Warm process/parser and same-text contextual cache after separate warmup"
        if warm
        else "Fresh worker process/model/parser and feature cache; OS cache uncontrolled",
    )
    save(root / "requests.json", requests)
    save(root / "checkpoints.json", checkpoints)
    save(
        root / "structured-checkpoints.json",
        dict(
            native=structured,
            delivered=deliveries,
            final=final_structured,
            expected=main_expectations(scenario),
        ),
    )
    save(root / "results.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--load", choices=["idle", "loaded"], default="loaded")
    p.add_argument("--warm", action="store_true")
    p.add_argument(
        "--scenario",
        choices=["ordinary", "correction"],
        default="ordinary",
    )
    p.add_argument("--profile")
    a = p.parse_args()
    result = run(a.root, a.load, a.warm, a.scenario, a.profile)
    sys.exit(result["status"] != "PASS")
