"""Bounded observations of ingress and native revision readiness.

A receipt describes an observed state. It never substitutes for final answer
freshness, and holds neither the SQL connection's transaction nor owner mutex
while waiting for progress.
"""

import time
from .atomspace import identity, variable as V

CONTRACT = "semantic-readiness-v18"
MAX_PROBES = 13
PROBE_INTERVAL = 0.25
MAX_WAIT = 3.0


def sql_rows(store, context, message=None):
    query = "SELECT m.id,m.payload,j.status,j.error FROM messages m JOIN jobs j ON m.id=j.message_id WHERE m.conversation=?"
    args = [context]
    if message:
        query += " AND m.id=?"
        args.append(message)
    return [
        dict(r)
        for r in store.connection.execute(
            query + " ORDER BY m.seq LIMIT 257", args
        ).fetchall()
    ]


def signature(rows):
    return [(r["id"], r["payload"], r["status"], r["error"]) for r in rows]


def classify(
    jobs,
    pending,
    *,
    omitted=0,
    coherent=True,
    profile_matches=True,
    required_message=None,
    expected_versions=None,
):
    statuses = {r.get("job_id", r.get("id")): r["status"] for r in jobs}
    expected_versions = expected_versions or {}
    versions = {r.get("job_id", r.get("id")): r.get("source_version") for r in jobs}
    failed = any(s == "failed" for s in statuses.values())
    target_ok = not required_message or statuses.get(required_message) == "done"
    versions_ok = all(versions.get(k) == v for k, v in expected_versions.items())
    complete = (
        bool(jobs)
        and target_ok
        and all(s in {"done", "cancelled"} for s in statuses.values())
        and not pending
        and not omitted
        and coherent
        and profile_matches
        and versions_ok
    )
    return dict(
        contract=CONTRACT,
        ready=complete,
        semantic_complete=complete,
        status="READY"
        if complete
        else "FAILED"
        if failed
        else "UNAVAILABLE_PROFILE"
        if not profile_matches
        else "INCOMPLETE",
        coherent=coherent,
        omitted=omitted,
        profile_matches=profile_matches,
        required_message=required_message,
        versions_match=versions_ok,
        pending_ingress=sum(s in {"pending", "running"} for s in statuses.values()),
        pending_revision_count=len(pending),
        cancelled=[k for k, s in statuses.items() if s == "cancelled"],
    )


def observe(store, space, context, profile, options):
    rows = sql_rows(store, context, options.get("message_id"))
    cv = [
        ",",
        ["Proposal", V("v"), "CONTEXT_VERSION", context, V("p"), "ACTIVE_INPUT"],
        ["Active", V("v")],
    ]
    work = [
        ",",
        ["Occurrence", V("o"), V("m"), V("s"), V("t"), V("k")],
        ["Work", V("o"), V("v"), "revise-context", V("c"), V("rank")],
        ["Message", V("m"), context, V("a"), V("time"), V("text"), V("seq")],
    ]
    native = space.read_batch(
        [
            dict(pattern=cv, template=V("v"), limit=2),
            dict(
                pattern=work,
                template=[
                    V("m"),
                    ["Work", V("o"), V("v"), "revise-context", V("c"), V("rank")],
                ],
                limit=257,
            ),
            dict(pattern=["Active", profile["id"]], template=None, limit=1),
            dict(
                pattern=[
                    ",",
                    ["Message", V("m"), context, V("a"), V("t"), V("x"), V("q")],
                    [
                        "Proposal",
                        V("v"),
                        "EVIDENCE_VERSION",
                        V("m"),
                        V("cause"),
                        "ACTIVE_INPUT",
                    ],
                    ["Active", V("v")],
                    [
                        "Proposal",
                        V("p"),
                        "SOURCE_PROFILE",
                        V("m"),
                        [V("v"), V("profile")],
                        "OPERATIONAL_NOT_SUPPORT",
                    ],
                ],
                template=[V("m"), V("v"), V("profile")],
                limit=257,
            ),
        ]
    )
    pending = native[1]
    if options.get("message_id"):
        pending = [p for p in pending if p[0] == options["message_id"]]
    after = sql_rows(store, context, options.get("message_id"))
    coherent = signature(rows) == signature(after) and len(native[0]) == 1
    native_sources = {}
    for mid, version, executed in native[3]:
        native_sources.setdefault(mid, []).append((version, executed))
    for row in after:
        sources = native_sources.get(row["id"], [])
        row["source_version"] = sources[0][0] if len(sources) == 1 else None
        row["executed_profile"] = sources[0][1] if len(sources) == 1 else None
    matches = bool(native[2]) and all(
        row["executed_profile"] == profile["id"]
        for row in after
        if row["status"] == "done"
    )
    receipt = classify(
        after,
        pending,
        omitted=max(0, len(after) - 256)
        + int(len(native[1]) >= 257)
        + int(len(native[3]) >= 257),
        coherent=coherent,
        profile_matches=matches,
        required_message=options.get("required_message"),
        expected_versions=options.get("expected_versions"),
    )
    receipt.update(
        state_revision=identity(
            CONTRACT,
            context,
            native[0],
            signature(after),
            pending,
            native[3],
            profile["id"],
        ),
        context_revision=native[0],
        profile_id=profile["id"],
    )
    return after[:256], pending, receipt


def wait(store, space, context, profile, options, deadline):
    duration = min(MAX_WAIT, max(0.0, float(options.get("wait_seconds", 0))))
    began = time.monotonic()
    until = min(deadline - 1.0, began + duration)
    probes = 0
    while True:
        rows, pending, receipt = observe(store, space, context, profile, options)
        probes += 1
        running = options.get("observe_running") and any(
            r["id"] == options["observe_running"] and r["status"] == "running"
            for r in rows
        )
        if (
            running
            or receipt["ready"]
            or receipt["status"] in {"FAILED", "UNAVAILABLE_PROFILE"}
            or probes >= MAX_PROBES
            or time.monotonic() >= until
        ):
            receipt.update(
                probes=probes,
                wait_seconds=time.monotonic() - began,
                probe_limit=MAX_PROBES,
            )
            return rows, pending, receipt
        time.sleep(min(PROBE_INTERVAL, max(0.0, until - time.monotonic())))
