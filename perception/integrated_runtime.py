"""Durable integrated refinement: bounded acknowledgements and persistent work."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time

from .atom_service import AtomClient
from .atomspace import identity, variable as V
from .contracts import Message, uid
from .integration import config_path
from .storage import SQLiteStore


def trace(config, **value):
    path = config_path(config, "trace_path")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(
                json.dumps(
                    dict(monotonic=time.monotonic(), pid=os.getpid(), **value),
                    allow_nan=False,
                )
                + "\n"
            )


def metadata(store, key, value):
    with store.connection:
        store.connection.execute(
            "INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value))
        )


def requested_id(config):
    # Identity computation only. Full asset/dimension validation belongs to startup.
    data = json.loads(config_path(config, "integrated_profile").read_text())
    for artifact in data["artifacts"].values():
        artifact.pop("path")
    return identity(
        "executed-profile-v19"
        if data.get("schema_version") == 7
        else "executed-profile-v18"
        if data.get("schema_version") == 6
        else "executed-profile-v17"
        if data.get("schema_version") == 5
        else "executed-profile-v16"
        if data.get("schema_version") == 4
        else "executed-profile-v14",
        data,
    )


def enqueue(config, message):
    store = SQLiteStore(config_path(config, "database"), timeout=0.1)
    try:
        if len(message.content) > int(config.get("max_message_chars", 12000)):
            return dict(
                status="UNAVAILABLE_ADMISSION",
                reason="message size",
                message=message.message_id,
            )
        c = store.connection
        c.execute("BEGIN IMMEDIATE")
        existing = c.execute(
            "SELECT payload FROM messages WHERE id=?", (message.message_id,)
        ).fetchone()
        count = c.execute(
            "SELECT COUNT(*) FROM jobs WHERE status IN ('pending','running')"
        ).fetchone()[0]
        if not existing and count >= int(config.get("max_pending", 64)):
            c.rollback()
            return dict(
                status="DEFERRED_ADMISSION",
                message=message.message_id,
                reason="queue bound",
            )
        withdrawn = message.provenance.get("withdraws_message_id")
        if withdrawn and not existing:
            prior = c.execute(
                "SELECT payload FROM messages WHERE id=?", (withdrawn,)
            ).fetchone()
            old = Message(**json.loads(prior[0])) if prior else None
            if (
                old is None
                or old.source_id != message.source_id
                or old.conversation_id != message.conversation_id
            ):
                c.rollback()
                raise ValueError(
                    "Correction requires the same authenticated source and context"
                )
            prior_status = c.execute(
                "SELECT status FROM jobs WHERE message_id=?", (withdrawn,)
            ).fetchone()[0]
            c.execute(
                "INSERT OR REPLACE INTO metadata VALUES (?,?)",
                (
                    "cancel:" + withdrawn,
                    json.dumps(
                        dict(
                            profile_id=requested_id(config),
                            replacement=message.message_id,
                            requested=time.time(),
                        )
                    ),
                ),
            )
            c.execute(
                "UPDATE jobs SET status='pending' WHERE message_id=? AND status='done'",
                (withdrawn,),
            )
            trace(
                config,
                phase="correction_ingress",
                job_id=withdrawn,
                replacement=message.message_id,
                prior_status=prior_status,
            )
        # Admission, cancellation and immutable insertion share one transaction.
        c.execute(
            "INSERT OR IGNORE INTO metadata VALUES (?,?)",
            (
                "arrival:" + message.message_id,
                json.dumps(
                    dict(
                        epoch=time.time(),
                        monotonic=time.monotonic(),
                        profile_id=requested_id(config),
                    )
                ),
            ),
        )
        store.enqueue(message)
        result = dict(
            status="PENDING",
            message=message.message_id,
            profile_id=requested_id(config),
            semantic_complete=False,
        )
        if os.getenv("ITER_RUNTIME_V19") == "1":
            from .admission import receipt

            result["admission"] = receipt(
                store, message.message_id, message.conversation_id, requested_id(config)
            )
        trace(config, phase="ingress", **result)
        return result
    finally:
        store.close()


class NativeReadback:
    """Only native query methods; no parser, default profile, model or encoder."""

    from .lazy_grounding import LazyPipeline as _L
    from .joint_grounding import JointPipeline as _J
    from .atom_pipeline import AtomPipeline as _A
    from .composition import CompositionalPipeline as _C

    _query = _L._query
    version = _L.version
    context_version = _L.context_version
    work = _L.work
    rows = _L.rows
    selection = _J.selection
    state = _J.state
    current_claims = _A.current_claims
    contextual_paths = _C.contextual_paths

    def __init__(self, space):
        self.space = space


def tool(config, action, options, deadline):
    from .integrated_profile import read_profile
    from .composition import native_frames, normalized_graph

    context = options.get(
        "conversation_id", os.getenv("ITER_CONVERSATION_ID", "iter-default")
    )
    space = AtomClient(
        config_path(config, "atom_socket"),
        timeout=2,
        deadline=deadline,
        trace=lambda r: trace(config, **r),
    )
    profile = read_profile(space)
    if profile is None:
        return dict(
            status="UNAVAILABLE_CONFIGURATION",
            reason="No executed native profile",
            semantic_complete=False,
        )
    admission = None
    if (
        os.getenv("ITER_RUNTIME_V19") == "1"
        and action in {"jobs", "refine"}
        and options.get("required_message")
    ):
        from .admission import receipt

        store = SQLiteStore(config_path(config, "database"), timeout=0.1)
        try:
            admission = receipt(
                store,
                options["required_message"],
                context,
                profile["id"],
                options.get("expected_admission"),
            )
        finally:
            store.close()
        trace(config, phase="admission_readback", **admission)
        if not admission["admitted"]:
            return dict(
                profile_id=profile["id"],
                result=dict(
                    status=admission["status"],
                    admission=admission,
                    jobs=[],
                    semantic_complete=False,
                    readiness=dict(
                        contract="semantic-readiness-v18",
                        status=admission["status"],
                        ready=False,
                    ),
                ),
            )
    read = NativeReadback(space)
    page = {}
    readiness18 = os.getenv("ITER_RUNTIME_V18") == "1"
    if (
        action in {"refine", "cancel"} or readiness18 and action in {"jobs", "answers"}
    ) and requested_id(config) != profile["id"]:
        return dict(
            status="UNAVAILABLE_CONFIGURATION",
            reason="Requested profile differs from executed native profile",
            profile_id=profile["id"],
            semantic_complete=False,
        )
    if action in {"refine", "cancel", "jobs"}:
        store = SQLiteStore(config_path(config, "database"), timeout=0.1)
        try:
            # Opt-in common consumer barrier: only requested-context jobs, with
            # all polling charged inside the tool's existing deadline.
            if not readiness18 and action == "jobs" and options.get("wait_seconds"):
                until = min(
                    deadline - 1.0,
                    time.monotonic()
                    + min(2.5, max(0.0, float(options["wait_seconds"]))),
                )
                wait_started = time.monotonic()
                polls = 0
                while time.monotonic() < until:
                    pending = store.connection.execute(
                        "SELECT m.id,j.status FROM messages m JOIN jobs j ON m.id=j.message_id WHERE m.conversation=? AND j.status IN ('pending','running') LIMIT 257",
                        (context,),
                    ).fetchall()
                    if options.get("message_id"):
                        pending = [
                            row for row in pending if row["id"] == options["message_id"]
                        ]
                    polls += 1
                    if not pending:
                        break
                    time.sleep(min(0.05, max(0, until - time.monotonic())))
                trace(
                    config,
                    phase="readiness_wait",
                    seconds=time.monotonic() - wait_started,
                    polls=polls,
                )
            if readiness18:
                from .readiness import wait as wait_ready

                records, pending_revision, readiness = wait_ready(
                    store, space, context, profile, options, deadline
                )
                trace(config, phase="readiness_wait_v18", action=action, **readiness)
            else:
                records = store.connection.execute(
                    "SELECT m.id,m.payload,j.status,j.error FROM messages m JOIN jobs j ON m.id=j.message_id WHERE m.conversation=? ORDER BY m.seq LIMIT 256",
                    (context,),
                ).fetchall()
                if options.get("message_id"):
                    records = [r for r in records if r["id"] == options["message_id"]]
            if not records:
                raise ValueError("No queued message in requested context")
            if action == "cancel":
                for r in records:
                    metadata(
                        store,
                        "cancel:" + r["id"],
                        dict(profile_id=profile["id"], requested=time.time()),
                    )
                    with store.connection:
                        store.connection.execute(
                            "UPDATE jobs SET status='pending' WHERE message_id=? AND status='done'",
                            (r["id"],),
                        )
            if action == "refine" and options.get("occurrence_id"):
                oid = options["occurrence_id"]
                matches = space.query(
                    ["Occurrence", oid, V("m"), V("s"), V("t"), V("x")], V("m"), 1
                )
                if not matches or matches[0] not in {r["id"] for r in records}:
                    raise ValueError("Occurrence outside requested context")
                req = [
                    "Proposal",
                    identity("refinement-request", context, oid),
                    "REFINEMENT_REQUEST",
                    oid,
                    context,
                    "REQUESTED",
                ]
                space.apply(req[1], [req])
                with store.connection:
                    store.connection.execute(
                        "UPDATE jobs SET status='pending',attempts=0 WHERE message_id=? AND status='done'",
                        (matches[0],),
                    )
            values = []
            for r in records:
                msg = Message(**json.loads(r["payload"]))
                native = space.query(
                    [
                        "Proposal",
                        V("p"),
                        "SOURCE_PROFILE",
                        msg.message_id,
                        V("v"),
                        "OPERATIONAL_NOT_SUPPORT",
                    ],
                    V("v"),
                    64,
                )
                version = (
                    read.version(msg.message_id) if native else "AWAIT_REGISTRATION"
                )
                executed = next((v[1] for v in native if v[0] == version), None)
                arrival = store.connection.execute(
                    "SELECT value FROM metadata WHERE key=?",
                    ("arrival:" + msg.message_id,),
                ).fetchone()
                values.append(
                    dict(
                        job_id=msg.message_id,
                        status=r["status"],
                        source_version=version,
                        context=msg.conversation_id,
                        profile_id=executed,
                        requested_profile_id=json.loads(arrival[0])["profile_id"]
                        if arrival
                        else None,
                        source_profile_history=native[-4:],
                        source_profile_history_limited=len(native) > 4,
                        error=r["error"],
                    )
                )
            result = dict(
                status="CANCELLATION_REQUESTED"
                if action == "cancel"
                else "COMPLETED"
                if all(r["status"] == "done" for r in records)
                else "TERMINAL_WITH_CANCELLATIONS"
                if all(r["status"] in {"done", "cancelled"} for r in records)
                else "FAILED"
                if any(r["status"] == "failed" for r in records)
                else "PENDING",
                semantic_complete=all(r["status"] == "done" for r in records),
                jobs=values,
                background_policy="Accepted work continues after acknowledgement; explicit cancel/source/profile guards apply",
            )
            if (
                profile["effective"].get("contracts", {}).get("revision")
                == "contextual-revision-v17"
            ):
                from .contextual_revision import revision_work

                pending_revision = revision_work(space, context)
                result["pending_revisions"] = [
                    dict(message=mid, occurrence=work[1], revision=work[5])
                    for mid, work in pending_revision
                ]
                if pending_revision:
                    result.update(status="PENDING_REVISION", semantic_complete=False)
            if readiness18:
                from .readiness import classify, observe, signature

                final_rows, pending_revision, final_observation = observe(
                    store, space, context, profile, options
                )
                coherent = final_observation["coherent"] and signature(
                    records
                ) == signature(final_rows)
                final_versions = {r["id"]: r["source_version"] for r in final_rows}
                coherent = coherent and all(
                    v["source_version"] == final_versions.get(v["job_id"])
                    for v in values
                    if v["status"] == "done"
                )
                matches = final_observation["profile_matches"] and all(
                    v["profile_id"] == profile["id"]
                    for v in values
                    if v["status"] == "done"
                )
                ready = classify(
                    values,
                    pending_revision,
                    omitted=final_observation["omitted"],
                    coherent=coherent,
                    profile_matches=matches,
                    required_message=options.get("required_message"),
                    expected_versions=options.get("expected_versions"),
                )
                ready.update(
                    state_revision=final_observation["state_revision"],
                    context_revision=final_observation["context_revision"],
                    profile_id=profile["id"],
                    wait_seconds=readiness["wait_seconds"],
                    probes=readiness["probes"] + 1,
                )
                result.update(
                    readiness=ready,
                    semantic_complete=ready["ready"] and action != "cancel",
                    pending_revisions=[
                        dict(message=mid, occurrence=work[1], revision=work[5])
                        for mid, work in pending_revision
                    ],
                )
                # Versioned readiness responses keep every bounded job identity,
                # active source/profile and error. Historical profile records
                # remain in the explicitly bounded top-level source_profiles.
                result["jobs"] = [
                    {
                        k: v[k]
                        for k in (
                            "job_id",
                            "status",
                            "source_version",
                            "profile_id",
                            "error",
                        )
                    }
                    for v in values
                ]
                if not ready["ready"]:
                    result["status"] = ready["status"]
        finally:
            store.close()
    elif action == "status":
        result = space.stats()
    elif action == "claims":
        result = read.current_claims(context)
    elif action == "answers":
        if (
            profile["effective"].get("contracts", {}).get("answers")
            == "native-answers-v16"
        ):
            before_ready = None
            if readiness18 and options.get("verify"):
                from .readiness import observe

                store = SQLiteStore(config_path(config, "database"), timeout=0.1)
                try:
                    _, _, before_ready = observe(store, space, context, profile, {})
                finally:
                    store.close()
            result = space.answer_page(dict(options, conversation_id=context))
            if readiness18 and result.get("status") == "CURRENT":
                from .readiness import observe

                store = SQLiteStore(config_path(config, "database"), timeout=0.1)
                try:
                    _, _, ready = observe(store, space, context, profile, {})
                finally:
                    store.close()
                coherent = (
                    before_ready is not None
                    and before_ready["state_revision"] == ready["state_revision"]
                )
                result.update(
                    semantic_complete=ready["ready"] and coherent,
                    readiness_revision=ready["state_revision"],
                )
            return result
        from .native_answers import answers

        result = answers(space, context)
    elif action == "paths":
        result = read.contextual_paths(context)
    elif action in {"frames", "normalized"}:
        result = (
            native_frames(space, context)
            if action == "frames"
            else normalized_graph(space, context)
        )
    elif action in {"occurrences", "selected", "unselected"}:
        mid = options["message_id"]
        if not space.query(
            ["Message", mid, context, V("s"), V("t"), V("x"), V("q")], limit=1
        ):
            raise ValueError("Message outside requested context")
        result = read.state(mid, 1024)
        if action != "occurrences":
            result = [
                r
                for r in result
                if (r["selected"] == "SELECTED") == (action == "selected")
            ]
    elif action == "query":
        result = space.query(
            options["pattern"],
            options.get("template"),
            min(1000, max(1, int(options.get("limit", 100)))),
        )
    elif action == "pln":
        result = space.pln(context, options["event_id"])
    elif action == "history":
        result = space.query(
            ["Assertion", V("a"), options["message_id"], *[V(str(i)) for i in range(7)]]
        )
    elif action == "evidence":
        result = space.query(
            ["Support", V("e"), options["assertion_id"], V("m"), V("c"), V("k")],
            limit=64,
        )
    else:
        raise ValueError("Unknown integrated action")
    if isinstance(result, list):
        total = len(result)
        offset = max(0, int(options.get("offset", 0)))
        result = result[offset : offset + max(1, min(16, int(options.get("limit", 4))))]
        while result and len(json.dumps(result, ensure_ascii=False)) > 3300:
            result.pop()
        page = dict(
            total=total,
            next_offset=offset + len(result) if offset + len(result) < total else None,
        )
    if admission is not None and isinstance(result, dict):
        result["admission"] = admission
    trace(
        config,
        phase="tool_return",
        action=action,
        profile_id=profile["id"],
        semantic_complete=result.get("semantic_complete")
        if isinstance(result, dict)
        else None,
    )
    response = dict(
        authority="actual PeTTa contextual AtomSpace",
        profile_id=profile["id"],
        source_profiles=source_profiles(space, context),
        result=result,
        **page,
    )
    if isinstance(result, dict) and "jobs" in result:
        result["jobs_omitted"] = 0
        while (
            len(result["jobs"]) > 1
            and len(json.dumps(response, ensure_ascii=False)) > 4500
        ):
            result["jobs"].pop()
            result["jobs_omitted"] += 1
        if result["jobs_omitted"] and "readiness" in result:
            result["readiness"].update(
                ready=False,
                semantic_complete=False,
                omitted=result["jobs_omitted"],
                status="INCOMPLETE",
            )
            result.update(semantic_complete=False, status="INCOMPLETE")
    return response


def snapshot(config, context, deadline):
    from .integrated_profile import read_profile

    space = AtomClient(
        config_path(config, "atom_socket"),
        timeout=1,
        deadline=deadline,
        trace=lambda r: trace(config, **r),
    )
    profile = read_profile(space)
    read = NativeReadback(space)
    claims = read.current_claims(context)
    return dict(
        authority="PeTTa &iter-perception",
        profile_id=profile["id"] if profile else None,
        source_profiles=source_profiles(space, context),
        context=context,
        epistemic_status="UNTRUSTED_CONTEXTUAL_OBSERVATIONS",
        claims=claims[-8:],
        omitted=max(0, len(claims) - 8),
        calibration="UNAVAILABLE",
    )


def source_profiles(space, context):
    rows = space.query(
        [
            ",",
            ["Message", V("m"), context, V("s"), V("t"), V("x"), V("q")],
            [
                "Proposal",
                V("p"),
                "SOURCE_PROFILE",
                V("m"),
                V("v"),
                "OPERATIONAL_NOT_SUPPORT",
            ],
        ],
        [V("m"), V("v")],
        64,
    )
    return dict(records=rows[-4:], limited=len(rows) > 4, query_limit=64)


class Cancellation:
    def __init__(self, store, mid):
        self.store, self.mid = store, mid

    def is_set(self):
        return (
            self.store.connection.execute(
                "SELECT 1 FROM metadata WHERE key=?", ("cancel:" + self.mid,)
            ).fetchone()
            is not None
        )


def cancel_pending(pipeline, mid, request):
    """Stop future publication while retaining already valid partial support."""
    old = pipeline.version(mid)
    version = identity("cancelled-input", mid, request)
    if old == version:
        return version
    pipeline.space.apply(
        identity("cancel-pending", mid, request),
        [
            [
                "Proposal",
                version,
                "EVIDENCE_VERSION",
                mid,
                "JOB_CANCELLED",
                "ACTIVE_INPUT",
            ],
            ["Active", version],
        ],
        [["Active", old], *pipeline.work(mid)],
        require=[["Active", old]],
    )
    return version


async def run_worker(config, once=False):
    from .atom_pipeline import seed_atoms
    from .atom_worker import defer
    from .integrated_profile import build_pipeline, publish_profile
    from .scheduling import Budget, BudgetExhausted

    start = time.monotonic()
    database = config_path(config, "database")
    database.parent.mkdir(parents=True, exist_ok=True)
    lock = open(str(database) + ".worker.lock", "a")
    store = None
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = SQLiteStore(database)
        client = AtomClient(
            config_path(config, "atom_socket"),
            timeout=3,
            trace=lambda r: trace(
                config, job_id=getattr(client, "current_job", None), **r
            ),
        )
        pipeline, profile = build_pipeline(client, config)
        prepare_operation = pipeline.prepare_operation

        def traced_prepare(message, work, budget):
            began = time.monotonic()
            client.current_operation = identity(
                "trace-operation", message.message_id, work, began
            )
            before_forwards, before_tokens = (
                pipeline.encoder.forward_calls,
                pipeline.encoder.tokens,
            )
            ok = False
            try:
                result = prepare_operation(message, work, budget)
                ok = True
                return result
            finally:
                trace(
                    config,
                    phase="operation_prepare",
                    job_id=message.message_id,
                    source_version=work[2],
                    operation=work[3],
                    operation_contract=work[4],
                    started=began,
                    seconds=time.monotonic() - began,
                    ok=ok,
                    forwards=pipeline.encoder.forward_calls - before_forwards,
                    tokens=pipeline.encoder.tokens - before_tokens,
                )

        pipeline.prepare_operation = traced_prepare
        register = pipeline.register

        def traced_register(message, budget):
            began = time.monotonic()
            client.current_operation = identity(
                "trace-registration", message.message_id, began
            )
            ok = False
            try:
                result = register(message, budget)
                ok = True
                return result
            finally:
                trace(
                    config,
                    phase="registration",
                    job_id=message.message_id,
                    started=began,
                    seconds=time.monotonic() - began,
                    ok=ok,
                )

        pipeline.register = traced_register
        # Startup is separately measured and charged; no per-tool model loading.
        trace(config, phase="worker_process_ready", seconds=time.monotonic() - start)
        began = time.monotonic()
        pipeline.encoder.load()
        trace(
            config, phase="model_ready", started=began, seconds=time.monotonic() - began
        )
        began = time.monotonic()
        pipeline.extractor.parse(
            Message(
                "startup", "internal", "runtime", "0", "A worker starts.", "startup", {}
            )
        )
        trace(
            config,
            phase="parser_ready",
            started=began,
            seconds=time.monotonic() - began,
        )
        publish_profile(client, profile)
        client.apply("contextual-seeds-v1", seed_atoms())
        trace(
            config,
            phase="startup",
            seconds=time.monotonic() - start,
            profile_id=profile["id"],
        )
        metadata(
            store,
            "executed_profile",
            dict(id=profile["id"], pid=os.getpid(), started=time.time()),
        )
        last = {}
        slices = {}
        stagnant = {}
        end = start + int(config.get("worker_lifetime_seconds", 1800))
        while time.monotonic() < end:
            client.deadline = time.monotonic() + 3
            c = store.connection
            if getattr(pipeline, "contracts17", False):
                from .contextual_revision import revision_work

                for recovery_mid, _ in revision_work(client):
                    with c:
                        c.execute(
                            "UPDATE jobs SET status='pending',attempts=0 WHERE message_id=? AND status='done'",
                            (recovery_mid,),
                        )
            c.execute("BEGIN IMMEDIATE")
            try:
                candidates = c.execute(
                    "SELECT m.payload,m.seq,j.attempts FROM messages m JOIN jobs j ON m.id=j.message_id WHERE (j.status='pending' OR (j.status='running' AND j.lease_until<?)) AND NOT EXISTS (SELECT 1 FROM messages e JOIN jobs ej ON e.id=ej.message_id WHERE e.conversation=m.conversation AND e.seq<m.seq AND ej.status IN ('pending','running')) ORDER BY m.seq LIMIT 256",
                    (time.time(),),
                ).fetchall()
                if not candidates:
                    c.commit()
                    chosen = None
                else:
                    chosen = min(
                        candidates,
                        key=lambda r: (
                            last.get(json.loads(r["payload"])["conversation_id"], 0),
                            r["seq"],
                        ),
                    )
                    message = Message(**json.loads(chosen["payload"]))
                    token = uid("lease")
                    c.execute(
                        "UPDATE jobs SET status='running',attempts=attempts+1,lease_token=?,lease_until=? WHERE message_id=?",
                        (
                            token,
                            time.time() + float(config.get("budget_seconds", 30)) + 10,
                            message.message_id,
                        ),
                    )
                    c.commit()
            except BaseException:
                c.rollback()
                raise
            if chosen is None:
                if once:
                    return
                await asyncio.sleep(0.05)
                continue
            last[message.conversation_id] = time.monotonic()
            mid = message.message_id
            client.current_job = mid
            slices[mid] = slices.get(mid, 0) + 1
            before = pipeline.work(mid)
            count_before = len(before)
            cancel = Cancellation(store, mid)
            budget = Budget(
                float(config.get("budget_seconds", 30)),
                int(config.get("max_operations", 32)),
                cancelled=cancel,
            )
            client.deadline = time.monotonic() + budget.seconds
            trace(
                config,
                phase="dispatch",
                job_id=mid,
                profile_id=profile["id"],
                slice=slices[mid],
                pending_before=count_before,
                queue_age_seconds=time.time()
                - json.loads(
                    c.execute(
                        "SELECT value FROM metadata WHERE key=?", ("arrival:" + mid,)
                    ).fetchone()[0]
                )["epoch"],
            )
            outcome = "PENDING"
            try:
                if len(message.content) > int(config.get("max_message_chars", 12000)):
                    raise ValueError("UNAVAILABLE_ADMISSION: message size")
                arrival = c.execute(
                    "SELECT value FROM metadata WHERE key=?", ("arrival:" + mid,)
                ).fetchone()
                if (
                    arrival is None
                    or json.loads(arrival[0])["profile_id"] != profile["id"]
                ):
                    raise ValueError("UNAVAILABLE_CONFIGURATION: stale queued profile")
                receipts = pipeline.run(message, budget)
                for receipt in receipts:
                    trace(
                        config,
                        phase="operation_completed",
                        job_id=mid,
                        operation=receipt.get("operation"),
                        seconds=receipt.get("seconds"),
                        profile_id=profile["id"],
                    )
                c.execute("BEGIN IMMEDIATE")
                if cancel.is_set():
                    c.rollback()
                    raise asyncio.CancelledError()
                store.finish(mid, token)
                outcome = "COMPLETED"
                trace(
                    config,
                    phase="completed",
                    job_id=mid,
                    profile_id=profile["id"],
                    operations=len(receipts),
                )
            except asyncio.CancelledError:
                client.deadline = time.monotonic() + 3
                if pipeline._query(
                    ["Message", mid, V("c"), V("s"), V("t"), V("x"), V("q")]
                ):
                    request = json.loads(
                        c.execute(
                            "SELECT value FROM metadata WHERE key=?", ("cancel:" + mid,)
                        ).fetchone()[0]
                    )
                    if request.get("replacement"):
                        pipeline.invalidate(
                            mid, "correction:" + request["replacement"], reenter=False
                        )
                    else:
                        cancel_pending(pipeline, mid, request)
                with c:
                    c.execute(
                        "UPDATE jobs SET status='cancelled',lease_until=0 WHERE message_id=? AND lease_token=?",
                        (mid, token),
                    )
                outcome = "CANCELLED"
            except (BudgetExhausted, TimeoutError):
                # A timed-out apply may already be committed. Next native Work read is
                # authoritative, and deterministic transaction IDs reconcile replay.
                defer(store, mid, token)
                trace(
                    config,
                    phase="deferred_or_uncertain_commit",
                    job_id=mid,
                    profile_id=profile["id"],
                )
            except Exception as error:
                store.finish(mid, token, type(error).__name__ + ": " + str(error))
                outcome = "FAILED"
                trace(
                    config,
                    phase="failure",
                    job_id=mid,
                    error=type(error).__name__ + ": " + str(error),
                )
            client.deadline = time.monotonic() + 3
            after = pipeline.work(mid)
            stagnant[mid] = (
                stagnant.get(mid, 0) + 1
                if before == after and outcome == "PENDING"
                else 0
            )
            if stagnant[mid] >= 3:
                with c:
                    c.execute(
                        "UPDATE jobs SET status='failed',error='Repeated phase exhaustion without native progress' WHERE message_id=? AND status='pending'",
                        (mid,),
                    )
                outcome = "FAILED_NO_PROGRESS"
            metadata(
                store,
                "progress:" + mid,
                dict(
                    profile_id=profile["id"],
                    pending=len(after),
                    slices=slices[mid],
                    status=outcome,
                    updated=time.time(),
                ),
            )
            trace(
                config,
                phase="progress",
                job_id=mid,
                profile_id=profile["id"],
                pending=len(after),
                status=outcome,
                seconds=time.monotonic() - budget.started,
                forwards=pipeline.encoder.forward_calls,
                tokens=pipeline.encoder.tokens,
            )
            if once:
                return
        trace(
            config,
            phase="bounded_shutdown",
            seconds=time.monotonic() - start,
            profile_id=profile["id"],
        )
    finally:
        if store:
            store.close()
        lock.close()


def switch_profile(config, replacement):
    """Explicit stopped-worker maintenance; completed old evidence retains provenance.

    Invalidates and versions pending sources before activating the replacement.
    Caller then starts the worker with `replacement`; tools never switch implicitly.
    Journal steps are idempotent and can be retried after interruption.
    """
    from .integrated_profile import build_pipeline, read_profile, publish_profile

    if config_path(config, "database") != config_path(
        replacement, "database"
    ) or config_path(config, "atom_socket") != config_path(replacement, "atom_socket"):
        raise ValueError(
            "Profile maintenance must retain the same ingress/native authority"
        )
    lock = open(str(config_path(config, "database")) + ".worker.lock", "a")
    store = None
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        space = AtomClient(config_path(config, "atom_socket"), timeout=3)
        pipeline, profile = build_pipeline(space, replacement)
        old = read_profile(space)
        store = SQLiteStore(config_path(config, "database"))
        rows = store.connection.execute(
            "SELECT message_id FROM jobs WHERE status IN ('pending','running')"
        ).fetchall()
        for row in rows:
            mid = row[0]
            if space.query(
                ["Message", mid, V("c"), V("s"), V("t"), V("x"), V("q")], limit=1
            ):
                pipeline.invalidate(
                    mid, "profile-switch:" + profile["id"], reenter=True
                )
            with store.connection:
                store.connection.execute(
                    "UPDATE jobs SET status='pending',lease_until=0,attempts=0 WHERE message_id=?",
                    (mid,),
                )
                previous = store.connection.execute(
                    "SELECT value FROM metadata WHERE key=?", ("arrival:" + mid,)
                ).fetchone()
                arrival = (
                    json.loads(previous[0])
                    if previous
                    else dict(epoch=time.time(), monotonic=time.monotonic())
                )
                arrival.update(profile_id=profile["id"])
                store.connection.execute(
                    "INSERT OR REPLACE INTO metadata VALUES (?,?)",
                    ("arrival:" + mid, json.dumps(arrival)),
                )
        if old and old["id"] != profile["id"]:
            space.apply(
                identity("retire-executed-profile", old["id"], profile["id"]),
                [
                    [
                        "Proposal",
                        identity("profile-transition", old["id"], profile["id"]),
                        "PROFILE_TRANSITION",
                        old["id"],
                        profile["id"],
                        "OPERATIONAL_NOT_SUPPORT",
                    ]
                ],
                [["Active", old["id"]]],
                require=[["Active", old["id"]]],
            )
        publish_profile(space, profile)
        return dict(
            previous=old["id"] if old else None,
            profile_id=profile["id"],
            invalidated_pending=[r[0] for r in rows],
        )
    finally:
        if store:
            store.close()
        lock.close()
