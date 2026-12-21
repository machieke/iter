"""Actual Iter entrypoint with bounded, page-aware deterministic local transport."""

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

from perception.answer_transport import native_view, _scope
from perception.atom_service import AtomServer
from perception.atomspace import AtomSpace
from perception.contracts import Message
from perception.integrated_profile import read_profile
from perception.integrated_runtime import enqueue
from perception.storage import SQLiteStore
from .cycle13_agent import CHANNEL as OLD_CHANNEL

from .cycle14_runtime import REPO, RUNTIME, TEXT
from .cycle19_common import configuration
from .cycle19_consumer import CoreConsumer
from .cycle19_consumer import JourneyConsumer
from .cycle19_journeys import plan
from .cycle16_fixtures import event
from .cycle17_check import check
from .cycle4_corpus import save
from .cycle8_corpus import sha

CHANNEL = OLD_CHANNEL.replace(
    '    return item["content"]',
    '    global _received_metadata\n    _received_metadata = {k:v for k,v in item.items() if k != "content"}\n    return item["content"]',
).replace(
    '    item=json.loads(Path("input.json").read_text())\n    return {k:v for k,v in item.items() if k != "content"}',
    "    return _received_metadata",
)
CHANNEL += "\ndef receive_with_metadata():\n    content=receive()\n    return content, perception_metadata() if content else {}\n"

DEPENDENCY = REPO / ".semantic/cycle-9/agent-runtime/repos/petta_lib_easypy"
CORE = [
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
CALL_CAP = 16
FIRST_QUERY_DELAY = 0


def _base_expectations(scenario):
    if scenario == "correction":
        text = "Alice inspected the engine. She repaired the pump."
        return [
            event(
                "main-2",
                text,
                "inspected",
                "inspect",
                [("agent", "Alice"), ("patient", "engine")],
            ),
            event(
                "main-2",
                text,
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(antecedent=("main-2", text, "Alice"))),
                    ("patient", "pump"),
                ],
            ),
        ]
    return [
        event(
            "main-1",
            TEXT,
            "repaired",
            "repair",
            [("agent", "mechanic"), ("patient", "engine")],
        ),
        event(
            "main-1",
            TEXT,
            "overheated",
            "overheat",
            [("participant", "engine", dict(last=True))],
        ),
    ]


def expectations(scenario):
    from perception.registration_lattice import source_version

    specs = _base_expectations(scenario)
    text = (
        "Alice inspected the engine. She repaired the pump."
        if scenario == "correction"
        else TEXT
    )
    mid = "main-2" if scenario == "correction" else "main-1"
    stamp = (
        "2026-12-15T00:00:02Z" if scenario == "correction" else "2026-12-15T00:00:01Z"
    )
    version = source_version(Message(mid, "fixture", "alice", stamp, text, "main-loop"))
    for spec in specs:
        spec.update(
            context="main-loop",
            source_id="alice",
            source_version=version,
            profile_matches=True,
        )
    return specs


def run(root, profile, scenario="ordinary", warm=False):
    os.environ["ITER_RUNTIME_V18"] = "1"
    os.environ["ITER_RUNTIME_V19"] = "1"
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["ITER_NATIVE_TRACE"] = str(root / "native-trace.jsonl")
    if profile != "B":
        os.environ["ITER_RUNTIME_V17"] = "1"
    else:
        os.environ.pop("ITER_RUNTIME_V17", None)
    runtime_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    from .cycle19_common import source_hashes

    runtime_sources = source_hashes()
    start = time.monotonic()
    deadline = start + 240
    stamps = {"trial_started": start}
    cpus = sorted(os.sched_getaffinity(0))[-4:]
    os.sched_setaffinity(0, cpus)
    background = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time\ne=time.monotonic()+300\nx=1\nwhile time.monotonic()<e:x=(x*1664525+1013904223)%4294967296",
            ]
        )
        for _ in range(2)
    ]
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
    channel = CHANNEL.replace(
        '    with Path("responses.jsonl")',
        '    if json.loads(content).get("cycle16_final"):\n        Path("complete.flag").write_text("all scheduled work delivered or explicitly incomplete")\n    with Path("responses.jsonl")',
    )
    (root / "channels/fixture.py").write_text(channel)
    cfg = configuration(root, profile)
    cfg["worker_lifetime_seconds"] = 600
    save(root / "config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    env = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str(root / "config.json"),
        ITER_CONVERSATION_ID="main-loop",
        ITER_TUI="0",
        ITER_MAX_CYCLES=str(24 if scenario.startswith("journey-") else CALL_CAP),
        ITER_COMPLETION_FILE=str(root / "complete.flag"),
        AI_API_KEY="local-fixture",
        LLM_MODEL="deterministic-local-fixture",
        LLM_BACKUP_MODEL="",
        PYTHONPATH=str(REPO),
        PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""),
        ITER_DYNAMIC_TRACE=str(root / "dynamic-trace.jsonl"),
        ITER_DYNAMIC_LIFETIME_TRACE=str(root / "dynamic-lifetimes.jsonl"),
    )
    inputs = [
        dict(
            message_id="main-1",
            content=TEXT,
            source_id="alice",
            timestamp="2026-12-15T00:00:01Z",
            conversation_id="main-loop",
        )
    ]
    if scenario == "correction":
        inputs[0]["content"] += " " + " ".join(
            f"Technician {i} inspected pump {i} beside engine {i}." for i in range(24)
        )
        inputs.append(
            dict(
                message_id="main-2",
                content="Alice inspected the engine. She repaired the pump.",
                source_id="alice",
                timestamp="2026-12-15T00:00:02Z",
                conversation_id="main-loop",
                provenance=dict(withdraws_message_id="main-1"),
            )
        )
    journey = scenario.startswith("journey-")
    if journey:
        stages = plan(scenario)
        inputs = [r["input"] for r in stages]
    required = stages[-1]["expected"] if journey else expectations(scenario)
    save(root / "input.json", inputs[1] if journey else inputs[0])
    save(root / "expectations-before-ingress.json", stages if journey else required)
    consumer = (
        JourneyConsumer(root, scenario) if journey else CoreConsumer(root, scenario)
    )
    support_audit = {}
    restart_receipt = {}
    correction_published = False

    def scope_now():
        return _scope(consumer.query if journey else dict(conversation_id="main-loop"))

    def expected_now():
        return consumer.expected if journey else required

    requests = []
    probes = []
    errors = []
    jobs = []
    workers = []
    exit_code = None
    atoms = []
    final = None
    with AtomSpace(root / "native", RUNTIME) as space:
        with AtomServer(cfg["atom_socket"], space) as server:
            owner = threading.Thread(target=server.serve_forever, daemon=True)
            owner.start()
            log = (root / "worker.log").open("w")
            try:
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
                while not read_profile(space):
                    if worker.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Worker readiness")
                    time.sleep(0.05)
                executed = read_profile(space)
                stamps["worker_ready"] = time.monotonic()
                if journey:
                    setup = inputs[0]
                    stamps["setup_admitted"] = time.monotonic()
                    if scenario == "journey-local":
                        save(root / "input.json", setup)
                        save(root / "setup-payload.json", dict(args=[], kwargs={}))
                        helper_started = time.monotonic()
                        subprocess.run(
                            [
                                sys.executable,
                                str(REPO / "utils.py"),
                                "--invoke",
                                str(root / "channels/fixture.py"),
                                "receive",
                                str(root / "setup-receipt.json"),
                                str(root / "setup-payload.json"),
                            ],
                            cwd=root,
                            env=env,
                            check=True,
                            timeout=5,
                        )
                        save(
                            root / "setup-helper.json",
                            dict(
                                seconds=time.monotonic() - helper_started,
                                normal_channel=True,
                                receipt=json.loads(
                                    (root / "setup-receipt.json").read_text()
                                ),
                            ),
                        )
                        save(root / "input.json", inputs[1])
                    else:
                        enqueue(
                            cfg,
                            Message(
                                setup["message_id"],
                                "fixture",
                                setup["source_id"],
                                setup["timestamp"],
                                setup["content"],
                                setup["conversation_id"],
                                setup.get("provenance", {}),
                            ),
                        )
                    while True:
                        q = SQLiteStore(cfg["database"])
                        status = q.status()
                        q.close()
                        if status == {"done": 1}:
                            break
                        if "failed" in status or time.monotonic() > deadline:
                            raise RuntimeError("Journey setup incomplete")
                        time.sleep(0.05)
                    stamps["setup_completed"] = time.monotonic()
                if warm:
                    stamps["warmup_admitted"] = time.monotonic()
                    enqueue(
                        cfg,
                        Message(
                            "warmup",
                            "fixture",
                            "runtime",
                            "2026-12-15T00:00:00Z",
                            inputs[0]["content"],
                            "warmup",
                        ),
                    )
                    while True:
                        q = SQLiteStore(cfg["database"])
                        status = q.status()
                        q.close()
                        if status == {"done": 1}:
                            break
                        if "failed" in status or time.monotonic() > deadline:
                            raise RuntimeError("Warmup incomplete")
                        time.sleep(0.05)
                    stamps["warmup_completed"] = time.monotonic()

                class Transport(BaseHTTPRequestHandler):
                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        nonlocal correction_published
                        try:
                            payload = json.loads(
                                self.rfile.read(int(self.headers["Content-Length"]))
                            )
                            index = len(requests)
                            requests.append(
                                dict(
                                    index=index,
                                    seconds=time.monotonic() - start,
                                    payload=payload,
                                )
                            )
                            if scenario == "journey-cursor" and consumer.phase == 0:
                                event_id = stages[0]["expected"][-1]["event"]
                                support_audit["before"] = space.pln(
                                    stages[0]["context"], event_id
                                )
                                support_audit["event"] = event_id
                                evidence = {
                                    a[1]
                                    for a in space.atoms("Evidence")
                                    if a[2] == "journey-1"
                                }
                                support_audit["groups"] = [
                                    a
                                    for a in space.atoms("Support")
                                    if a[1] in evidence
                                ]
                            if (
                                scenario == "journey-local"
                                and consumer.phase == 1
                                and not (
                                    root / "local-reference-observer.json"
                                ).exists()
                            ):
                                from .cycle18_fixtures import occurrence
                                from perception.atomspace import variable as V

                                oid = occurrence(
                                    dict(
                                        id=inputs[0]["message_id"],
                                        text=inputs[0]["content"],
                                        source=inputs[0]["source_id"],
                                        timestamp=inputs[0]["timestamp"],
                                        context=inputs[0]["conversation_id"],
                                        provenance=inputs[0].get("provenance", {}),
                                    ),
                                    "Lena",
                                )
                                local = space.query(
                                    [
                                        "Reference",
                                        oid,
                                        V("r"),
                                        "OCCURRENCE_LOCAL_ONLY",
                                        inputs[0]["message_id"],
                                    ]
                                )
                                role = space.query(
                                    [
                                        "Reference",
                                        oid,
                                        V("r"),
                                        "ROLE_HEAD_ONLY",
                                        inputs[0]["message_id"],
                                    ]
                                )
                                save(
                                    root / "local-reference-observer.json",
                                    dict(
                                        occurrence=oid,
                                        local=local,
                                        role=role,
                                        local_only=bool(local) and not role,
                                        seconds=time.monotonic() - start,
                                        observer_only=True,
                                    ),
                                )
                            consumer.receive(payload, time.monotonic() - start)
                            if journey and consumer.restart_requested:
                                before_restart = time.monotonic()
                                previous = workers[-1]
                                previous.terminate()
                                previous.wait(timeout=10)
                                restarted = subprocess.Popen(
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
                                workers.append(restarted)
                                while True:
                                    q = SQLiteStore(cfg["database"])
                                    row = q.connection.execute(
                                        "SELECT value FROM metadata WHERE key='executed_profile'"
                                    ).fetchone()
                                    q.close()
                                    metadata = json.loads(row[0]) if row else {}
                                    if metadata.get("pid") == restarted.pid:
                                        break
                                    if (
                                        restarted.poll() is not None
                                        or time.monotonic() >= deadline
                                    ):
                                        raise RuntimeError(
                                            "Restart readiness incomplete"
                                        )
                                    time.sleep(0.05)
                                restart_receipt.update(
                                    old_pid=previous.pid,
                                    new_pid=restarted.pid,
                                    ready=True,
                                    seconds=time.monotonic() - before_restart,
                                )
                                consumer.restart_requested = False
                            if journey:
                                for delivery in consumer.deliveries:
                                    if "native_fidelity" not in delivery:
                                        with space.mutex:
                                            current = native_view(
                                                space,
                                                _scope(
                                                    stages[delivery["phase"]]["query"]
                                                ),
                                            )
                                        delivery["native_fidelity"] = (
                                            delivery["view"] == current
                                        )
                            began = time.monotonic()
                            with space.mutex:
                                view = native_view(space, scope_now())
                            q = SQLiteStore(cfg["database"])
                            admitted = {
                                r["message_id"]: r["status"]
                                for r in q.connection.execute(
                                    "SELECT message_id,status FROM jobs"
                                )
                            }
                            q.close()
                            required_mid = (
                                inputs[consumer.phase]["message_id"]
                                if journey
                                else inputs[-1]["message_id"]
                            )
                            probes.append(
                                dict(
                                    publication_complete=admitted.get(required_mid)
                                    == "done"
                                    and view["manifest"].get("semantic_complete", True),
                                    index=index,
                                    phase=consumer.phase if journey else None,
                                    seconds=time.monotonic() - start,
                                    cost_seconds=time.monotonic() - began,
                                    check=check(view, expected_now()),
                                    native=view,
                                    delivered_equal=bool(consumer.deliveries)
                                    and consumer.deliveries[-1]["view"] == view,
                                )
                            )
                            if (
                                scenario == "correction"
                                and consumer.running_observed
                                and not correction_published
                            ):
                                save(root / "input.json", inputs[1])
                                correction_published = True
                                stamps["correction_trigger"] = time.monotonic()
                            call, name, arguments = consumer.next()
                            if call.get("wait_seconds"):
                                time.sleep(
                                    min(
                                        call["wait_seconds"],
                                        max(0, deadline - time.monotonic()),
                                    )
                                )
                            if call["action"] == "answers" and consumer.first_query:
                                consumer.first_query = False
                                stamps["fixed_query_wait_started"] = time.monotonic()
                                time.sleep(
                                    min(
                                        FIRST_QUERY_DELAY,
                                        max(0, deadline - time.monotonic()),
                                    )
                                )
                                stamps["fixed_query_wait_completed"] = time.monotonic()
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
                                                    id=call["id"],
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
                env["BASE_URL"] = f"http://127.0.0.1:{transport.server_port}/v1"
                try:
                    stamps["main_launch"] = time.monotonic()
                    with (root / "main.log").open("w") as mainlog:
                        main = subprocess.Popen(
                            [
                                "swipl",
                                "-q",
                                "-s",
                                str(REPO / "experiments/semantic/cycle10_main.pl"),
                                "--",
                                str(RUNTIME),
                                str(REPO / "iter.metta"),
                            ],
                            cwd=root,
                            env=env,
                            stdout=mainlog,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        try:
                            exit_code = main.wait(
                                timeout=max(1, deadline - time.monotonic())
                            )
                        except subprocess.TimeoutExpired:
                            os.killpg(main.pid, signal.SIGTERM)
                            main.wait(timeout=10)
                            errors.append("240-second main deadline")
                    stamps["main_exit"] = time.monotonic()
                    while True:
                        q = SQLiteStore(cfg["database"])
                        jobs = [
                            dict(r)
                            for r in q.connection.execute(
                                "SELECT message_id,status,error FROM jobs"
                            )
                        ]
                        q.close()
                        if (
                            all(j["status"] not in {"pending", "running"} for j in jobs)
                            or time.monotonic() >= deadline
                        ):
                            break
                        time.sleep(0.05)
                    stamps["native_terminal"] = time.monotonic()
                    with space.mutex:
                        final = native_view(space, scope_now())
                    if scenario == "journey-cursor" and "event" in support_audit:
                        support_audit["after"] = space.pln(
                            stages[0]["context"], support_audit["event"]
                        )
                        support_audit["active_old_support"] = [
                            r
                            for r in support_audit.get("groups", [])
                            if space.query(["Active", r[1]])
                        ]
                        support_audit["history_retained"] = any(
                            a[2] == "journey-1" for a in space.atoms("Evidence")
                        )
                        from .cycle15_runtime import derivation_withdrawn

                        support_audit["derivation_withdrawn"] = derivation_withdrawn(
                            support_audit["before"],
                            support_audit["after"],
                            {a[4] for a in support_audit["groups"]},
                        )
                    stamps["final_native_probe"] = time.monotonic()
                    atoms = space.atoms()
                finally:
                    transport.shutdown()
                    http.join()
            except Exception as error:
                errors.append(repr(error))
                executed = read_profile(space)
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.terminate()
                    worker.wait(timeout=15)
                log.close()
                server.shutdown()
                owner.join()
                for process in background:
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=10)
    stamps["cleanup_completed"] = time.monotonic()
    dynamic = (
        [json.loads(s) for s in (root / "dynamic-trace.jsonl").read_text().splitlines()]
        if (root / "dynamic-trace.jsonl").exists()
        else []
    )
    calls = [r for r in dynamic if r["function"] == "run" and "/tools/" in r["path"]]
    lifetimes = (
        [
            json.loads(s)
            for s in (root / "dynamic-lifetimes.jsonl").read_text().splitlines()
        ]
        if (root / "dynamic-lifetimes.jsonl").exists()
        else []
    )
    by_id = {r["call_id"]: r for r in lifetimes}
    for call in calls:
        call["parent_lifetime_seconds"] = by_id.get(call["call_id"], {}).get("seconds")

    trace = (
        [json.loads(s) for s in Path(cfg["trace_path"]).read_text().splitlines()]
        if Path(cfg["trace_path"]).exists()
        else []
    )
    expected = {"main-1": "cancelled" if scenario == "correction" else "done"}
    if scenario == "correction":
        expected["main-2"] = "done"
    if journey:
        expected = {r["message_id"]: "done" for r in inputs}
        for item in inputs:
            withdrawn = item.get("provenance", {}).get("withdraws_message_id")
            if withdrawn in expected:
                expected[withdrawn] = "cancelled"
    if warm:
        expected["warmup"] = "done"
    terminal = {j["message_id"]: j["status"] for j in jobs} == expected
    inflight = scenario not in {"correction", "journey-concurrent"} or any(
        r["phase"] == "correction_ingress" and r["prior_status"] == "running"
        for r in trace
    )
    charged = (
        (
            max(
                stamps[k]
                for k in ["main_exit", "native_terminal", "final_native_probe"]
            )
            - start
        )
        if all(
            k in stamps for k in ["main_exit", "native_terminal", "final_native_probe"]
        )
        else None
    )
    delivered = consumer.deliveries[-1]["view"] if consumer.deliveries else None
    result = dict(
        status="PASS"
        if exit_code == 0
        and not errors
        and terminal
        and inflight
        and (
            consumer.finished
            and consumer.sent_final
            and not consumer.errors
            and all(
                d["check"]["correct"] and d.get("native_fidelity")
                for d in consumer.deliveries
            )
            and {d["phase"] for d in consumer.deliveries}
            == {
                i
                for i, stage in enumerate(stages)
                if not stage.get("intermediate_only") and not stage.get("setup_only")
            }
            and (scenario != "journey-concurrent" or consumer.stale_seen)
            and (scenario != "journey-recovery" or restart_receipt.get("ready"))
            and (
                scenario != "journey-local"
                or json.loads((root / "local-reference-observer.json").read_text())[
                    "local_only"
                ]
            )
            if journey
            else consumer.core == 10
        )
        and len(calls) == len(consumer.issued) <= (24 if journey else 16)
        and all(
            c["ok"]
            and c["parent_lifetime_seconds"] is not None
            and c["parent_lifetime_seconds"] < 5
            for c in calls
        )
        and charged is not None
        and charged <= 240
        else "FAIL",
        arm=profile,
        runtime_revision=runtime_revision,
        source_hashes_at_start=runtime_sources,
        sources_unchanged=runtime_sources == source_hashes(),
        profile=executed,
        scenario=scenario,
        warm=warm,
        core_calls=consumer.core,
        tool_calls=len(calls),
        planned_calls=consumer.issued,
        max_tool_seconds=max(
            (c["parent_lifetime_seconds"] or c["seconds"] for c in calls), default=None
        ),
        helper_parent_lifetimes=lifetimes,
        charged_completion_seconds=charged,
        native_complete_seconds=stamps["native_terminal"] - start
        if "native_terminal" in stamps
        else None,
        native_check=check(
            final, required, stages[-1]["alternatives"] if journey else None
        )
        if final
        else None,
        delivered_check=check(
            delivered, required, stages[-1]["alternatives"] if journey else None
        )
        if delivered
        else None,
        delivery_fidelity=delivered is not None and delivered == final,
        first_complete_native_seconds=next(
            (p["seconds"] for p in probes if p["publication_complete"]), None
        ),
        first_native_correct_seconds=next(
            (p["seconds"] for p in probes if p["check"]["correct"]), None
        ),
        first_faithful_delivered_seconds=next(
            (p["seconds"] for p in probes if p["delivered_equal"]), None
        ),
        first_useful_delivered_seconds=next(
            (
                d["seconds"]
                for d in consumer.deliveries
                if (
                    d["check"]["correct"]
                    if journey
                    else check(d["view"], required)["correct"]
                )
            ),
            None,
        ),
        journey=journey,
        journey_prefix_fidelity=[
            d.get("native_fidelity", False) for d in consumer.deliveries
        ]
        if journey
        else [],
        prefix_checks=[d.get("check") for d in consumer.deliveries] if journey else [],
        interrupted_cursor=getattr(consumer, "interrupted", None),
        stale_cursor_seen=getattr(consumer, "stale_seen", None),
        restart=restart_receipt,
        correction_support_audit=support_audit,
        retries=consumer.retries,
        consumer_errors=consumer.errors,
        errors=errors,
        terminal_exact=terminal,
        correction_in_flight=inflight,
        jobs=jobs,
        main_exit_code=exit_code,
        stamps={k: v - start for k, v in stamps.items()},
        seconds=time.monotonic() - start,
        actual_entrypoint="iter.metta !(main)",
        scripted_transport=True,
        live_generative_quality=False,
        fixed_first_query_wait_seconds=FIRST_QUERY_DELAY,
        entrypoint_sha256=sha(REPO / "iter.metta"),
        cpu_affinity=cpus,
        load_processes=2,
    )
    for name, value in [
        ("results", result),
        ("requests", requests),
        ("native-probes", probes),
        ("deliveries", consumer.deliveries),
        ("atoms", atoms),
    ]:
        save(root / (name + ".json"), value)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"profile", "planned_calls"}}
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--profile", default="R")
    p.add_argument(
        "--scenario",
        choices=[
            "ordinary",
            "correction",
            "journey-recovery",
            "journey-concurrent",
            "journey-local",
        ],
        default="ordinary",
    )
    p.add_argument("--warm", action="store_true")
    a = p.parse_args()
    result = run(a.root, a.profile, a.scenario, a.warm)
    sys.exit(result["status"] != "PASS")
