"""Cycle 19 numerical evidence reduction; no acceptance selection or inference."""

import json
from pathlib import Path
from statistics import mean
from collections import Counter
from .cycle19_common import ROOT, PUBLIC, assert_frozen
from .cycle19_accept import schedule
from .cycle16_check import check as event_check
from .cycle4_corpus import save
from .cycle8_corpus import sha


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def terminal(path):
    if not path.exists():
        return None
    rows = [
        json.loads(json.loads(line)["content"])
        for line in path.read_text().splitlines()
        if line
    ]
    return next(
        (r for r in reversed(rows) if r.get("cycle16_final") or r.get("final")), None
    )


def transport_accounting(path, result):
    calls = {c["id"]: c for c in result.get("planned_calls", [])}
    captured = {}
    for request in read(path / "requests.json", []):
        for message in request["payload"]["messages"]:
            cid = message.get("tool_call_id")
            content = str(message.get("content", ""))
            if message.get("role") == "tool" and cid in calls and "{" in content:
                # Later prompt histories may truncate old responses. Retain the
                # first actual response, not a later [TRUNCATED] placeholder.
                captured.setdefault(cid, content[content.index("{") :])
    answers = {k: c for k, c in calls.items() if c["action"] == "answers"}
    missing = sorted(set(answers) - set(captured))
    lengths = [len(captured[k]) for k in answers if k in captured]
    return dict(
        answer_calls=len(answers),
        page_requests=sum(not c["options"].get("verify") for c in answers.values()),
        verification_requests=sum(
            bool(c["options"].get("verify")) for c in answers.values()
        ),
        captured_answer_responses=len(lengths),
        missing_response_ids=missing,
        max_serialized_envelope_characters=max(lengths, default=None),
        serialized_envelope_bound_pass=bool(lengths)
        and not missing
        and max(lengths) <= 5000,
        scope="Actual delivered JSON envelope; the pre-existing transcript Step timestamp prefix is outside that envelope. Verification requests include stale-cursor checks.",
    )


def mains():
    cells = []
    for cell in schedule():
        name = cell["name"]
        result = read(ROOT / name / "results.json", {})
        validity = read(ROOT / f"{name}-validity.json", {})
        final = terminal(ROOT / name / "responses.jsonl")
        valid = validity.get("valid") is True
        transport = transport_accounting(ROOT / name, result)
        cleanup_bound = result.get("seconds", float("inf")) <= 240
        parent_path = ROOT / name / "dynamic-lifetimes.jsonl"
        parent_helpers = (
            [json.loads(line) for line in parent_path.read_text().splitlines()]
            if parent_path.exists()
            else []
        )
        helper_bounds = bool(parent_helpers) and all(
            r.get("seconds", 6) < 5 and r.get("status") == "returned"
            for r in parent_helpers
        )
        complete = bool(
            valid
            and helper_bounds
            and cleanup_bound
            and transport["serialized_envelope_bound_pass"]
            and result.get("status") == "PASS"
            and (result.get("native_check") or {}).get("correct")
            and (result.get("delivered_check") or {}).get("correct")
            and result.get("delivery_fidelity")
            and final
            and final.get("status") == "CURRENT_COMPLETE"
        )
        cells.append(
            dict(
                cell,
                attempted=validity.get("attempted", False),
                valid=valid,
                receipt_available=bool(result),
                native_check_available=result.get("native_check") is not None,
                native_correct=(result.get("native_check") or {}).get("correct"),
                delivered_check_available=result.get("delivered_check") is not None,
                delivered_correct=(result.get("delivered_check") or {}).get("correct"),
                fidelity=result.get("delivery_fidelity"),
                clean_exit=result.get("main_exit_code") == 0 if result else None,
                core_actions=result.get("core_calls"),
                tool_calls=result.get("tool_calls"),
                max_helper_seconds=result.get("max_tool_seconds"),
                all_helper_bounds=helper_bounds,
                all_helper_count=len(parent_helpers),
                max_any_parent_helper_seconds=max(
                    (r["seconds"] for r in parent_helpers), default=None
                ),
                final_status=final.get("status") if final else "NOT_DELIVERED",
                final_delivered=final is not None,
                complete_within_bounds=complete,
                charged_seconds=result.get("charged_completion_seconds"),
                penalized_seconds=(
                    result["charged_completion_seconds"] if complete else 240
                )
                if valid
                else None,
                errors=result.get("errors", []),
                consumer_errors=result.get("consumer_errors", []),
                correction_in_flight=result.get("correction_in_flight"),
                stale_cursor_seen=result.get("stale_cursor_seen"),
                restart=result.get("restart"),
                prefix_checks=result.get("prefix_checks"),
                final_budget_decision=(
                    read(ROOT / name / "budget-decisions.json", []) or [None]
                )[-1],
                phase_timestamps=result.get("stamps"),
                cleanup_inclusive_seconds=result.get("seconds"),
                cleanup_inclusive_bound_pass=cleanup_bound,
                transport_accounting=transport,
                setup_helper=read(ROOT / name / "setup-helper.json"),
                local_reference_coverage=read(
                    ROOT / name / "local-reference-observer.json"
                ),
                planned_calls=result.get("planned_calls", []),
                source_sha256=sha(ROOT / name / "results.json") if result else None,
            )
        )
    pairs = []
    for pair in range(6):
        old, new = [
            next(c for c in cells if c.get("pair") == pair and c["arm"] == arm)
            for arm in ["R18", "R19"]
        ]
        valid = old["valid"] and new["valid"]
        both = old["complete_within_bounds"] and new["complete_within_bounds"]
        pairs.append(
            dict(
                pair=pair,
                scenario=old["scenario"],
                valid=valid,
                R18=old["penalized_seconds"],
                R19=new["penalized_seconds"],
                successful_pair_ratio=new["charged_seconds"] / old["charged_seconds"]
                if both
                else None,
                both_complete=both,
            )
        )
    valid_pairs = sum(p["valid"] for p in pairs)
    means = {
        arm: mean(c["penalized_seconds"] for c in cells if c["arm"] == arm)
        if valid_pairs == 6
        else None
        for arm in ["R18", "R19"]
    }
    scenarios = {
        s: {
            a: mean(p[a] for p in pairs if p["scenario"] == s)
            if all(p["valid"] for p in pairs if p["scenario"] == s)
            else None
            for a in ["R18", "R19"]
        }
        for s in ["ordinary", "correction"]
    }
    nonregression = (
        valid_pairs == 6
        and means["R19"] <= means["R18"]
        and all(v["R19"] <= v["R18"] for v in scenarios.values())
    )
    return dict(
        cells=cells,
        pairs=pairs,
        valid_pairs=valid_pairs,
        mean_penalized_seconds=means,
        cleanup_inclusive_penalized_means={
            a: mean(
                c["cleanup_inclusive_seconds"] if c["complete_within_bounds"] else 240
                for c in cells
                if c["arm"] == a
            )
            if valid_pairs == 6
            else None
            for a in ["R18", "R19"]
        },
        scenario_means=scenarios,
        cost_nonregression=nonregression,
        successes={
            a: sum(c["complete_within_bounds"] for c in cells if c["arm"] == a)
            for a in ["R18", "R19", "S19"]
        },
        denominators=dict(R18=6, R19=6, S19=3),
        failure_penalty_seconds=240,
        invalid_or_unexecuted_cost=None,
        scope="Fixed controlled pairs; successful ratios describe their subset only. No population speed/reliability claim.",
        timing_scope="The frozen harness charged_completion_seconds ends at final native probe; its seconds field also includes cleanup. Both must fit 240 seconds here. Cleanup-inclusive costs are reported separately without changing the frozen raw receipts.",
    )


def worker(path, data=None):
    data = read(path / "results.json", {}) if data is None else data
    rows = data.get("records", [])
    summaries = []
    for row in rows:
        view = row["native"]
        details = {
            r["value"]["occurrence"]: r["value"]
            for r in view["records"].values()
            if r["kind"] == "contextual_binding"
        }
        inventories = []
        for expected in row.get("alternatives") or []:
            actual = details.get(expected["occurrence"], {})
            want, have = expected["eligible"], actual.get("eligible", [])
            retrieved = {
                r["occurrence"]: r.get("source_version")
                for r in actual.get("retrieved", [])
            }
            inventories.append(
                dict(
                    occurrence=expected["occurrence"],
                    expected_inventory=want,
                    actual_inventory=have,
                    expected_order=expected.get("eligible_order"),
                    expected_versions=expected["versions"],
                    actual_versions=retrieved,
                    exclusions=[
                        r
                        for r in actual.get("retrieved", [])
                        if r.get("reason") != "ELIGIBLE"
                    ],
                    exclusion_count=actual.get("exclusion_count"),
                    eligible_lower_bound=actual.get("eligible_lower_bound"),
                    scan_source_versions=actual.get("scan_source_versions"),
                    exact_set=set(want) == set(have),
                    order=(have == expected["eligible_order"])
                    if "eligible_order" in expected
                    else None,
                    missing=sorted(set(want) - set(have)),
                    out_of_set=sorted(set(have) - set(want)),
                    versions_match=all(
                        retrieved.get(o) == expected["versions"].get(o) for o in have
                    ),
                    accepted_match=actual.get("antecedent") == expected["accepted"],
                    accepted=actual.get("antecedent"),
                    expected_accepted=expected["accepted"],
                    conflict_match=actual.get("conflict") == expected["conflict"],
                    conflict=actual.get("conflict"),
                    expected_conflict=expected["conflict"],
                    admission_complete=actual.get("admission_complete"),
                    expected_complete=expected["admission_complete"],
                    eligible_count=actual.get("eligible_count"),
                    admission_overflow=actual.get("admission_overflow"),
                    scan_complete=actual.get("scan_complete"),
                    excluded_audit_complete=actual.get("excluded_audit_complete"),
                    semantic_coverage=actual.get("semantic_coverage"),
                )
            )
        summaries.append(
            dict(
                case=row["case"],
                event_correct=event_check(view, row["expected"])["correct"],
                full_contract=row["native_check"]["correct"],
                fidelity=row["delivery_fidelity"],
                delivered_correct=(row.get("delivered_check") or {}).get("correct"),
                failure=row.get("failure"),
                inventories=inventories,
                failures=row["native_check"]["failures"],
                metadata_unavailable=row["native_check"].get(
                    "metadata_unavailable", []
                ),
                pages=len(row["pages"]),
                max_page_seconds=max(
                    (p["seconds"] for p in row["pages"]), default=None
                ),
            )
        )
    inventories = [i for r in summaries for i in r["inventories"]]
    observed_profiles = sorted({r["native"]["manifest"]["profile"] for r in rows})
    return dict(
        profile_id=observed_profiles[0] if len(observed_profiles) == 1 else None,
        profile_label=data.get("profile"),
        observed_profiles=observed_profiles,
        checkpoints=len(rows),
        scenarios=len({r["scenario"] for r in rows}),
        event_correct=sum(r["event_correct"] for r in summaries),
        full_contract=sum(r["full_contract"] for r in summaries),
        delivered_fidelity=sum(r["fidelity"] for r in summaries),
        inventory_checkpoints=len(inventories),
        metadata_unavailable_checkpoints=sum(
            bool(r["metadata_unavailable"]) for r in summaries
        ),
        exact_inventories=sum(i["exact_set"] for i in inventories),
        missing_candidates=sum(len(i["missing"]) for i in inventories),
        out_of_set_candidates=sum(len(i["out_of_set"]) for i in inventories),
        failures=[
            r
            for r in summaries
            if not r["full_contract"] or not r["fidelity"] or r["failure"]
        ],
        records=summaries,
        source_sha256=sha(path / "results.json")
        if (path / "results.json").exists()
        else None,
    )


def components(path):
    data = read(path / "results.json", {})
    records = data.get("records", [])
    pairs = {}
    for row in records:
        pairs.setdefault(row["id"], {})[row["arm"]] = row
    changes = []
    for identifier, arms in pairs.items():
        if set(arms) != {"S18", "S19"}:
            changes.append(dict(id=identifier, failure="missing paired arm"))
            continue
        a, b = arms["S18"], arms["S19"]
        different = [
            k
            for k in [
                "native_predictions",
                "controls",
                "registered",
                "failure",
                "pending",
            ]
            if a[k] != b[k]
        ]
        if different or a["failure"] or b["failure"] or a["pending"] or b["pending"]:
            changes.append(
                dict(
                    id=identifier,
                    fields=different,
                    before={k: a[k] for k in different},
                    after={k: b[k] for k in different},
                    failures=[a["failure"], b["failure"]],
                    pending=[a["pending"], b["pending"]],
                )
            )
    return dict(
        sources=len(pairs),
        records=len(records),
        changes=changes,
        exact_unchanged_sources=len(pairs) - len(changes),
        summary=data.get("summary"),
        source_sha256=sha(path / "results.json") if data else None,
    )


def trace_cost(path):
    methods = Counter()
    evaluations = Counter()
    rpc_seconds = evaluation_seconds = wait_seconds = 0.0
    probes = malformed = 0
    forwards = tokens = prepares = uncertain = 0
    for name in ["trace.jsonl", "native-trace.jsonl"]:
        source = path / name
        if not source.exists():
            continue
        with source.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if row.get("phase") == "native_rpc":
                    methods[row["method"]] += 1
                    rpc_seconds += row.get("seconds", 0)
                elif row.get("phase") == "native_evaluation":
                    evaluations[row["operation"]] += 1
                    evaluation_seconds += row.get("execute_receive_decode_seconds", 0)
                elif row.get("phase") in {"readiness_wait", "readiness_wait_v18"}:
                    wait_seconds += row.get("wait_seconds", row.get("seconds", 0))
                    probes += row.get("probes", row.get("polls", 0))
                elif row.get("phase") == "operation_prepare":
                    prepares += 1
                    forwards += row.get("forwards", 0)
                    tokens += row.get("tokens", 0)
                elif row.get("phase") == "deferred_or_uncertain_commit":
                    uncertain += 1
    return dict(
        rpcs=dict(methods),
        native_evaluations=dict(evaluations),
        cumulative_rpc_seconds=rpc_seconds,
        cumulative_native_evaluation_seconds=evaluation_seconds,
        cumulative_readiness_wait_seconds=wait_seconds,
        readiness_probes=probes,
        malformed_trace_lines=malformed,
        observed_neural_forward_deltas=forwards,
        observed_neural_token_deltas=tokens,
        operation_preparations=prepares,
        deferred_or_uncertain_commit_events=uncertain,
        interpretation="Nested/overlapping spans are descriptive; do not add them to charged completion time.",
    )


def compute_costs(jobs):
    result = {}
    for name in sorted(jobs):
        root = ROOT / name
        folders = sorted(
            {
                p.parent
                for p in root.rglob("*.jsonl")
                if p.name in {"trace.jsonl", "native-trace.jsonl"}
            }
        )
        rows = [trace_cost(p) for p in folders]
        counters = {}
        for field in ["rpcs", "native_evaluations"]:
            counter = Counter()
            for row in rows:
                counter.update(row[field])
            counters[field] = dict(counter)
        numbers = {
            field: sum(row[field] for row in rows)
            for field in [
                "cumulative_rpc_seconds",
                "cumulative_native_evaluation_seconds",
                "cumulative_readiness_wait_seconds",
                "readiness_probes",
                "observed_neural_forward_deltas",
                "observed_neural_token_deltas",
                "operation_preparations",
                "deferred_or_uncertain_commit_events",
                "malformed_trace_lines",
            ]
        }
        raw = read(root / "results.json", {})
        result[name] = dict(
            trace_directories=[str(p.relative_to(ROOT)) for p in folders],
            trace_available=bool(folders),
            **counters,
            **numbers,
            separate_reported_forwards=raw.get("forwards"),
            separate_reported_tokens=raw.get("tokens"),
            separate_fresh_offline_forwards=raw.get("fresh_offline_forwards"),
            accounting="Operation-preparation counters are observed deltas, including failed preparations. Standalone/component/offline counters are separate and must not be blindly added. Untraced test/native work has unavailable detailed counts, not asserted zero cost; its supervised wall/CPU/RSS remain included.",
        )
    return result


def cohort_summary(name):
    path = ROOT / name
    raw = read(path / "results.json", {})
    job_receipt = read(ROOT / "jobs" / (name + ".json"), {})
    # A supervisor interruption can precede the parent's aggregation. Preserve
    # every durably recorded child checkpoint without calling the package complete.
    child_records = [
        row
        for child in sorted(path.glob("sequence-*/results.json"))
        for row in read(child, {}).get("records", [])
    ]
    recovered = max(0, len(child_records) - len(raw.get("records", [])))
    if recovered:
        raw["records"] = child_records
    failed = list(raw.get("failures", []))
    blocked = list(raw.get("blocked", []))
    if job_receipt.get("status") == "FAILED":
        for pending in sorted(path.glob("sequence-*/pending-transition.json")):
            marker = read(pending)
            if not any(
                f.get("case") == marker["case"] and f.get("prefix") == marker["prefix"]
                for f in failed
            ):
                failed.append(
                    dict(
                        marker,
                        error="Package interrupted with transition pending; completion unconfirmed",
                        resource_failure=job_receipt.get("failure"),
                    )
                )
    if recovered or (failed and not raw.get("failures")):
        from .cycle19_worker import cohort

        phase = (
            "historical"
            if name.startswith("history-")
            else name.removeprefix("acceptance-").rsplit("-", 1)[0]
        )
        planned_prefixes = [
            (c["name"], i) for c in cohort(phase) for i in range(len(c["messages"]))
        ]
        present = {(r["scenario"], r["prefix"]) for r in raw.get("records", [])}
        present.update((f["case"], f["prefix"]) for f in failed if "prefix" in f)
        present.update((f["case"], f["prefix"]) for f in blocked)
        for f in failed:
            if "prefix" not in f:
                continue
            boundary = planned_prefixes.index((f["case"], f["prefix"]))
            for case, prefix in planned_prefixes[boundary + 1 :]:
                if (case, prefix) not in present and (
                    name.startswith("history-") or case == f["case"]
                ):
                    blocked.append(
                        dict(
                            case=case,
                            prefix=prefix,
                            reason="Dependent suffix after interrupted transition; no substitute execution",
                        )
                    )
                    present.add((case, prefix))
    result = worker(path, raw)
    expected_profile = read(PUBLIC / "cycle-19-selection.json")["profiles"][
        "S18" if name.endswith("S18") else "S19"
    ]["id"]
    planned = (
        60
        if name.startswith("history-confirmation")
        else 47
        if "legacy" in name
        else 8
        if "reference_" in name
        else 24
    )
    if raw.get("planned") not in {None, planned}:
        raise ValueError("Cohort denominator changed: " + name)
    result.update(
        package=name,
        planned=planned,
        completed=len(raw.get("records", [])),
        attempted=len(raw.get("records", [])) + sum("prefix" in f for f in failed),
        failed_transitions=[f for f in failed if "prefix" in f],
        package_failures=failed,
        blocked=blocked,
        unexecuted=max(
            0,
            planned
            - len(raw.get("records", []))
            - sum("prefix" in f for f in failed)
            - len(blocked),
        ),
        isolated=raw.get("isolated"),
        recovered_durable_child_records=recovered,
        resource_status=job_receipt.get("status"),
        resource_failure=job_receipt.get("failure"),
        control_attempt_accounted=bool(
            job_receipt.get("pid")
            and job_receipt.get("status") in {"COMPLETED", "FAILED"}
            and job_receipt.get("failure") is None
            and raw.get("profile") == "S18"
            and raw.get("planned") == planned
            and result["observed_profiles"] == [expected_profile]
            and len(raw.get("records", []))
            + sum("prefix" in f for f in failed)
            + len(blocked)
            == planned
        ),
        status="PASS"
        if job_receipt.get("status") == "COMPLETED"
        and result["observed_profiles"] == [expected_profile]
        and planned
        and len(raw.get("records", [])) == planned
        and not failed
        and result["full_contract"] == planned
        and result["delivered_fidelity"] == planned
        and all(
            r.get("semantic_complete") and not r.get("failure")
            for r in raw.get("records", [])
        )
        else "FAIL",
    )
    return result


def overhead(path):
    cost = trace_cost(path)
    dynamic = []
    trace = []
    for name, target in [("dynamic-trace.jsonl", dynamic), ("trace.jsonl", trace)]:
        p = path / name
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    target.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    helpers = [r for r in dynamic if r.get("function") == "receive"]
    handoff = [r for r in trace if r.get("phase") == "channel_handoff"]
    cost.update(
        all_dynamic_helpers=len(dynamic),
        channel_receives=len(helpers),
        channel_helper_seconds=sum(r.get("seconds", 0) for r in helpers),
        max_any_dynamic_seconds=max(
            (r.get("seconds", 0) for r in dynamic), default=None
        ),
        handoff_checks=len(handoff),
        added_intakes=sum(r["intake"] for r in handoff),
        handoff_check_seconds=sum(r["seconds"] for r in handoff),
        admission_readbacks=sum(r.get("phase") == "admission_readback" for r in trace),
        main_iterations=len(read(path / "requests.json", [])),
    )
    return cost


def history_integrity(name):
    """Reduce retained native answers/journal receipts; no new native execution."""
    path = ROOT / name / "sequence-00"
    rows = read(path / "results.json", {}).get("records", [])
    by_case = {(r["scenario"], r["prefix"]): r for r in rows}
    boundary = []
    for prefix in [2, 3, 4]:
        row = by_case.get(("variant-original-withdrawal", prefix))
        boundary.append(
            dict(
                absolute_checkpoint=35 + prefix,
                available=row is not None,
                correct=row["native_check"]["correct"] if row else None,
                current_answer_count=len(row["native"]["manifest"]["answers"])
                if row
                else None,
                pending_revisions=row["native"]["manifest"].get("pending_revisions")
                if row
                else None,
                semantic_complete=row.get("semantic_complete") if row else None,
                delivered_fidelity=row.get("delivery_fidelity") if row else None,
            )
        )
    mixed = []
    for case in ["dev-mixed-message", "variant-mixed-message"]:
        states = []
        available = []
        for prefix in [1, 2, 3]:
            row = by_case.get((case, prefix))
            available.append(row is not None)
            evidence = {
                e
                for r in (row or {}).get("native", {}).get("records", {}).values()
                if r["kind"] == "answer"
                and r["value"]["predicate"] == "predicate:overheat"
                for e in r["value"]["evidence"]
            }
            states.append(sorted(evidence))
        mixed.append(
            dict(
                case=case,
                available_prefixes=available,
                unrelated_support_ids_by_prefix=states,
                preserved=(bool(states[0]) and states[0] == states[1] == states[2])
                if all(available)
                else None,
            )
        )
    active_work = set()
    added = removed = 0
    journal = path / "native/journal.jsonl"
    journal_records = []
    if journal.exists():
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            journal_records.append(record)
            request = record["request"]
            for operation in ["remove", "add"]:
                for atom in request.get(operation, []):
                    if atom[0] == "Work" and atom[3] == "revise-context":
                        key = json.dumps(atom, sort_keys=True)
                        if operation == "add":
                            added += 1
                            active_work.add(key)
                        else:
                            removed += 1
                            active_work.discard(key)
    trace = path / "trace.jsonl"
    errors = []
    if trace.exists():
        for line in trace.read_text().splitlines():
            row = json.loads(line)
            if row.get("error"):
                errors.append(
                    {
                        k: row[k]
                        for k in [
                            "phase",
                            "job_id",
                            "method",
                            "error",
                            "seconds",
                            "request_id",
                            "callsite",
                            "query_head",
                        ]
                        if k in row
                    }
                )
    log = path / "worker.log"
    log_text = log.read_text() if log.exists() else ""
    native_trace = path / "native-trace.jsonl"
    native_rows = (
        [json.loads(line) for line in native_trace.read_text().splitlines()]
        if native_trace.exists()
        else []
    )
    journal_events = [r for r in native_rows if r["phase"] == "native_journal"]
    reconciliations = []
    for error in errors:
        if error.get("method") != "apply":
            continue
        rid = error["request_id"]
        matches = [
            i for i, row in enumerate(journal_events) if row.get("request_id") == rid
        ]
        related = [r for r in native_rows if r.get("request_id") == rid]
        successful_return = any(
            r["phase"] == "native_server" and r.get("method") == "apply"
            for r in related
        )
        native_applies = [
            r
            for r in related
            if r["phase"] == "native_evaluation" and r.get("operation") == "apply"
        ]
        successful_return = (
            successful_return
            and bool(native_applies)
            and any(
                r["phase"] == "native_evaluation"
                and r.get("operation") == "query"
                and r.get("query_head") == "Delta"
                and r["observed"] > native_applies[-1]["observed"]
                for r in related
            )
        )
        if len(journal_events) == len(journal_records) and len(matches) == 1:
            record = journal_records[matches[0]]
            request = record["request"]
            reconciliations.append(
                dict(
                    request_id=rid,
                    transaction_id=request["id"],
                    delta_hash=request["hash"],
                    journal_sequence=record["sequence"],
                    journal_checksum=record["checksum"],
                    added_atoms=len(request["add"]),
                    removed_atoms=len(request["remove"]),
                    source_guards=request.get("require"),
                    native_commit_readback_succeeded=successful_return,
                    outcome="NATIVE_COMMITTED_CLIENT_ACK_LOST_WORKFLOW_FAILED"
                    if successful_return
                    else "DURABLE_INTENT_WITHOUT_COMMIT_CONFIRMATION",
                    proof="Journal events and records have one-to-one ordered correspondence. The same request has a native apply, Delta query and native_server success event; the pinned handler emits that event only after apply returns, which requires matching Delta readback. No write was retried.",
                    native_trace_sha256=sha(native_trace),
                )
            )
    return dict(
        recorded_checkpoints=len(rows),
        old_failure_boundary=boundary,
        same_message_unrelated_support=mixed,
        revision_work_added=added,
        revision_work_removed=removed,
        revision_work_remaining_in_journal_replay=len(active_work),
        scheduled_restarts=[
            dict(case=r["case"], **r["restart"]) for r in rows if r.get("restart")
        ],
        journal_sha256=sha(journal) if journal.exists() else None,
        native_errors=errors,
        worker_log_sha256=sha(log) if log.exists() else None,
        cancellation_cleanup_timeout=bool(
            "asyncio.exceptions.CancelledError" in log_text
            and "TimeoutError: timed out" in log_text
        ),
        cancellation_cleanup_limit_seconds=3,
        uncertain_acknowledgement_reconciliation=reconciliations,
        cancellation_timeout_scope="Existing aggregate cleanup deadline. A failing read near that deadline does not prove that the individual query is slow; no causal withdrawal repair is claimed.",
        scope="Retained checkpoint native views plus durable journal intents; a journal intent alone is not an acknowledgement. Final native/readiness/fidelity receipts provide the completion checks.",
    )


def resources():
    jobs = {}
    cpu = {}
    peak_disk = 0
    minimum_free = None
    unhealthy = []
    for p in (ROOT / "jobs").glob("*.json"):
        if p.name.endswith(".lease.json"):
            continue
        r = read(p, {})
        if "started_utc" not in r:
            continue
        jobs[p.stem] = r
    for p in (ROOT / "jobs").glob("*.observations.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            for pid, value in r.get("cumulative_cpu_seconds", {}).items():
                cpu[pid] = max(cpu.get(pid, 0), value)
    for p in (ROOT / "jobs").glob("*.samples.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            peak_disk = max(peak_disk, r["artifact_bytes"])
            minimum_free = (
                r["free_bytes"]
                if minimum_free is None
                else min(minimum_free, r["free_bytes"])
            )
            if not r["healthy"]:
                unhealthy.append(dict(job=p.stem, epoch=r["epoch"]))
    return dict(
        jobs=jobs,
        attempts=len(jobs),
        status_counts=dict(Counter(r["status"] for r in jobs.values())),
        peak_aggregate_sampled_rss_bytes=max(
            (r.get("peak_sampled_rss_bytes", 0) for r in jobs.values()), default=0
        ),
        maximum_sampling_gap_seconds=max(
            (r.get("max_sample_gap_seconds", 0) for r in jobs.values()), default=0
        ),
        registered_cpu_seconds=sum(cpu.values()),
        cpu_completeness="Sampled own plus reaped children; subsecond final tails may be absent. Nested worker/native timings are not additive.",
        peak_sampled_artifact_bytes=peak_disk,
        minimum_sampled_free_bytes=minimum_free,
        unhealthy_samples=unhealthy,
        cleanup=read(ROOT / "cleanup.json"),
        accounting_note="unit-candidate-1 was registered numerical but included the pinned parser test; it executed within the original primary window and limits. It is included in local cost and neural accounting.",
        resource_failures={
            n: r.get("failure") for n, r in jobs.items() if r.get("failure")
        },
        fits=0,
        paid_api_usd=0,
        paid_gpu_usd=0,
        window=read(PUBLIC / "cycle-19-resource-plan.json"),
    )


def main():
    assert_frozen()
    main_results = mains()
    main_results["journeys"] = dict(
        inherited_complete=sum(
            c["complete_within_bounds"]
            for c in main_results["cells"]
            if c["scenario"] in {"journey-recovery", "journey-concurrent"}
        ),
        inherited_denominator=2,
        local_complete=sum(
            c["complete_within_bounds"]
            for c in main_results["cells"]
            if c["scenario"] == "journey-local"
        ),
        local_denominator=1,
    )
    main_results["overhead"] = {
        c["name"]: overhead(ROOT / c["name"]) for c in main_results["cells"]
    }
    main_results["protocol_findings"] = []
    for cell in main_results["cells"]:
        decision = cell.get("final_budget_decision") or {}
        if (
            cell["scenario"] == "journey-recovery"
            and (cell.get("restart") or {}).get("ready")
            and cell["final_status"] == "INCOMPLETE"
            and decision.get("calls_left") == 1
            and decision.get("verification") == 0
            and decision.get("provably_fits")
        ):
            main_results["protocol_findings"].append(
                dict(
                    run=cell["name"],
                    kind="POST_RESTART_VERIFICATION_NOT_RESERVED",
                    evidence="After the final prefix verification triggers a worker restart, the controller retains reader.current and reserves zero revalidation calls. The last slot sends honest INCOMPLETE instead of the required post-restart verification and final current delivery.",
                    attribution="Existing reservation/restart interaction; exposed by this fixed run. No causal claim that the new resolver introduced it.",
                )
            )
    for pair in main_results["pairs"]:
        names = [
            c["name"] for c in main_results["cells"] if c.get("pair") == pair["pair"]
        ]
        views = [read(ROOT / n / "consumer-current.json") for n in names]
        pair["delivered_views_equal"] = (
            views[0] == views[1] if all(v is not None for v in views) else None
        )
    save(PUBLIC / "cycle-19-main-results.json", main_results)
    names = [
        "acceptance-development-S19",
        "acceptance-variants-S19",
        "history-confirmation-1",
        "history-confirmation-2",
        "acceptance-legacy-S19",
        "acceptance-reference_development-S19",
        "acceptance-reference_variants-S19",
        "acceptance-variants-S18",
        "acceptance-reference_development-S18",
        "acceptance-reference_variants-S18",
    ]
    cohorts = {n: cohort_summary(n) for n in names}
    save(PUBLIC / "cycle-19-cohort-results.json", cohorts)
    histories = {
        f"history-confirmation-{i}": history_integrity(f"history-confirmation-{i}")
        for i in [1, 2]
    }
    save(PUBLIC / "cycle-19-history-integrity.json", histories)
    component = {
        split: components(ROOT / f"components-{split}")
        for split in ["development", "regression"]
    }
    import hashlib

    for value in component.values():
        for change in value["changes"]:
            for field in ["before", "after"]:
                if field in change:
                    change[field + "_sha256"] = hashlib.sha256(
                        json.dumps(change.pop(field), sort_keys=True).encode()
                    ).hexdigest()
            if "failures" in change:
                failures = change.pop("failures")
                change["failure_present"] = [bool(f) for f in failures]
                change["failure_details_sha256"] = hashlib.sha256(
                    json.dumps(failures, sort_keys=True).encode()
                ).hexdigest()
    save(PUBLIC / "cycle-19-components.json", component)
    validation = {
        n: read(ROOT / n / "results.json", {})
        for n in [
            "pinned-assets-and-raw-scores",
            "verification-faults-S19",
            "verification-parity-S19",
            "verification-parity-R19",
            "verification-neural-S19",
        ]
    }
    validation["full_suite"] = read(ROOT / "fresh-suite-summary.json", {})
    validation["targeted_tests"] = read(ROOT / "jobs/targeted-regression.json", {})
    validation["diagnostics"] = {
        n: read(ROOT / "jobs" / f"{n}.json", {})
        for n in [
            "diagnostic-1-baseline-fresh-withdrawal",
            "diagnostic-2-baseline-accumulated-withdrawal",
            "diagnostic-3-reference-contract-faults",
            "diagnostic-4-admission-ordering",
            "diagnostic-5-paired-baseline-withdrawal",
            "diagnostic-6-reference-capacity-follow-up",
        ]
    }
    save(PUBLIC / "cycle-19-validation.json", validation)
    res = resources()
    save(PUBLIC / "cycle-19-resources.json", res)
    save(PUBLIC / "cycle-19-compute-costs.json", compute_costs(res["jobs"]))
    s19 = [
        r
        for n, r in cohorts.items()
        if n.endswith("S19") or n.startswith("history-confirmation")
    ]

    def job(n):
        return res["jobs"].get(n, {}).get("status") == "COMPLETED"

    complete = main_results["successes"].get("R19", 0) == 6
    history = all(
        cohorts[f"history-confirmation-{i}"]["status"] == "PASS" for i in [1, 2]
    )
    evidence_integrity = history and all(
        all(r["preserved"] for r in h["same_message_unrelated_support"])
        and h["revision_work_added"] > 0
        and h["revision_work_remaining_in_journal_replay"] == 0
        and all(r["semantic_equal"] for r in h["scheduled_restarts"])
        and all(
            r["correct"]
            and r["semantic_complete"]
            and r["delivered_fidelity"]
            and not r["pending_revisions"]
            for r in h["old_failure_boundary"]
        )
        for h in histories.values()
    )
    reference = all(
        cohorts[n]["status"] == "PASS"
        for n in [
            "acceptance-reference_development-S19",
            "acceptance-reference_variants-S19",
        ]
    )
    controls_accounted = all(
        r["control_attempt_accounted"] for n, r in cohorts.items() if n.endswith("S18")
    )
    regression = (
        validation["full_suite"].get("status") == "PASS"
        and all(
            component[s]["sources"] == n and not component[s]["changes"]
            for s, n in [("development", 48), ("regression", 54)]
        )
        and all(
            job(n)
            for n in [
                "pinned-assets-and-raw-scores",
                "verification-neural-S19",
                "verification-parity-S19",
                "verification-parity-R19",
                "components-development",
                "components-regression",
            ]
        )
    )
    values = {
        "G1": (
            "PASS"
            if reference and job("diagnostic-6-reference-capacity-follow-up")
            else "FAIL",
            "Shared native reference outcomes, guards and complete reference cohorts",
        ),
        "G2": (
            "PASS" if evidence_integrity and job("verification-faults-S19") else "FAIL",
            "Recovery/evidence integrity including accumulated history",
        ),
        "G3": (
            "PASS"
            if job("diagnostic-4-admission-ordering")
            and validation["full_suite"].get("status") == "PASS"
            and all(
                c["all_helper_bounds"]
                for c in main_results["cells"]
                if c["all_helper_count"]
            )
            and not main_results["protocol_findings"]
            else "FAIL",
            "Durable admission, coherent readiness, bounded transport, reservation and truthful receipt controls",
        ),
        "G4": (
            "PASS" if complete and main_results["valid_pairs"] == 6 else "FAIL",
            "Six of six core completions and six valid runtime pairs",
        ),
        "G5": (
            "PASS"
            if main_results["journeys"]["inherited_complete"] == 2
            and main_results["journeys"]["local_complete"] == 1
            else "FAIL",
            "Two inherited journeys and one separately measured local-only journey",
        ),
        "G6": (
            "PASS"
            if controls_accounted and all(r["status"] == "PASS" for r in s19)
            else "FAIL",
            "Complete S19 worker cohorts and fully accounted S18 control attempts",
        ),
        "G7": (
            "PASS" if history else "FAIL",
            "Two original-order 60-prefix confirmations without resets",
        ),
        "G8": (
            "PASS" if regression else "FAIL",
            "Fresh full suite, 48/54 component controls and pinned numerical/native verification",
        ),
        "G9": (
            "BLOCKED_ANNOTATION",
            "Zero independently reviewed messages or sequences; existing pilot unchanged",
        ),
        "G10": (
            "PASS"
            if read(PUBLIC / "cycle-19-publication.json", {}).get("verified")
            and read(ROOT / "cleanup.json", {}).get("clean")
            and not res["unhealthy_samples"]
            else "PENDING_PUBLICATION",
            "Reports, manifests, clean tree and matching Git/API publication",
        ),
    }
    gates = {k: dict(status=v[0], meaning=v[1]) for k, v in values.items()}
    runtime = all(
        gates[g]["status"] == "PASS" for g in ["G2", "G3", "G4", "G7", "G8", "G10"]
    )
    semantic = runtime and all(gates[g]["status"] == "PASS" for g in ["G1", "G5", "G6"])
    save(
        PUBLIC / "cycle-19-gates.json",
        dict(
            gates=gates,
            research_runtime_qualified=runtime,
            research_semantics_qualified=semantic,
            independent_validation=False,
            defaults_enabled=False,
            historical_cycle18_cost_gate="FAIL",
            cost_is_not_new_gate=True,
            selected_research_runtime="R19" if runtime else "R17/R2",
            selected_semantic_fallback="v16 reference-composition",
        ),
    )
    write_reports(
        main_results, cohorts, component, gates, runtime, semantic, res, validation
    )


def write_reports(m, c, component, gates, runtime, semantic, res, validation):
    def cost(value):
        return "unavailable" if value is None else f"{value:.3f}"

    history_complete = sum(
        c[f"history-confirmation-{i}"]["status"] == "PASS" for i in [1, 2]
    )
    lines = [
        "# Cycle 19 — native reference resolution and complete contextual delivery",
        "",
        f"R19 completes {m['successes']['R19']}/6 core workflows across {m['valid_pairs']}/6 valid runtime pairs. S19 completes {m['journeys']['inherited_complete']}/2 inherited journeys and {m['journeys']['local_complete']}/1 new local-only journey. Full accumulated-history confirmations: {history_complete}/2. Research runtime qualification: **{runtime}**; S19 qualification: **{semantic}**. Defaults remain off and v16 remains the semantic fallback.",
        "",
        "S19 shares one native resolver across initial binding, clarification and recovery. Typed current role projections and occurrence epochs distinguish active mappings from historical references; supported local-only identities can clarify without fabrication or global equality. R19 performs one bounded normal channel intake when a requested message is absent, acknowledges the immutable admitted payload, and keeps admission separate from semantic readiness.",
        "",
        "The old withdrawal timeout did not reproduce in the frozen fresh/38-prefix diagnostic. No timeout or dependency optimization was introduced. Two full post-freeze history attempts provide separate evidence below; the historical failure remains recorded.",
        "",
        "| Actual-main run | Final status | Core actions | Tool calls | Charged seconds | Complete within bounds |",
        "|---|---|---:|---:|---:|---|",
    ]
    for cell in m["cells"]:
        lines.append(
            f"| {cell['name']} | {cell['final_status']} | {cell['core_actions']} | {cell['tool_calls']} | {cell['charged_seconds']:.3f} | {cell['complete_within_bounds']} |"
            if cell["charged_seconds"] is not None
            else f"| {cell['name']} | unavailable | — | — | — | False |"
        )
    lines += [
        "",
        "The first R19 correction attempt delivered the correct current answer but completed only nine of ten mandatory actions at sixteen calls. Recovery delivered all three correct prefixes, then restarted the worker with only the final-send slot left. Its reservation retained the earlier reader CURRENT state and counted zero post-restart verification calls; terminal INCOMPLETE was honest, but this reservation gap fails G3. Concurrent delivery correctly rejected the stale cursor and delivered two prefixes, then stopped because four calls could not cover three remaining pages, verification and send. These fixed acceptance failures were not retried. The small local-only journey delivered all three prefixes and a final CURRENT_COMPLETE at 22 calls; its native observer confirmed an existing local reference and no role-head mapping before clarification.",
        "",
        "| Cohort | Completed / planned | Correct full contract | Failed transitions | Blocked | Unexecuted |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in c.items():
        lines.append(
            f"| {name} | {r['completed']}/{r['planned']} | {r['full_contract']} | {len(r['failed_transitions'])} | {len(r['blocked'])} | {r['unexecuted']} |"
        )
    lines += [
        "",
        "History confirmation 1 was scheduled to supply sixty distinct historical coverage checkpoints; confirmation 2 is a separate required attempt, not sixty new examples. Confirmation 1 failed at checkpoint 58 after 57 correct checkpoints, blocking two. Confirmation 2 failed at the original checkpoint 38 after 37 correct checkpoints, blocking 22. Both failures occurred during the existing three-second cancellation cleanup. The second exact withdrawal transaction was committed and its native Delta readback succeeded after the client timed out; the worker did not complete the transition or deliver a final answer. No write was retried and no timeout limit was increased. [History integrity](cycle-19-history-integrity.json) preserves this acknowledgement reconciliation, available boundary checks, same-message unrelated Support identities, pending recovery and scheduled restarts. [Cohort accounting](cycle-19-cohort-results.json) preserves candidate sets/order/versions, accepted bindings and delivered fidelity. S18 control failures retain their dependent blocked suffixes while later independent sequences continue.",
        "",
        "The focused development reference cohort improves from four completed/correct checkpoints, two failed clarifications and two blocked withdrawals in S18 to 8/8 correct in S19. The large focused variant also clarifies and withdraws correctly in S19. The small variant remains incorrect in both arms: the unchanged admission policy labels Lena, Iris and Nia NOT_SUBJECT, admits only Mira instead of the four expected subjects, and makes a unique commitment. All three pronoun/clarification/withdrawal checkpoints are incorrect despite faithful delivery. S19 therefore completes eight reference-variant checkpoints but passes only five; S18 completes six, passes three, fails one transition and blocks one. These inherited admission failures are distinguished from the shared resolver's supported local/role outcomes. They still fail the complete reference-cohort requirement and worker gate. Expectations and admission revision 2 were not changed after exposure.",
        "",
        f"Paired penalized mean seconds, R18 → R19: {cost(m['mean_penalized_seconds']['R18'])} → {cost(m['mean_penalized_seconds']['R19'])}. Ordinary: {cost(m['scenario_means']['ordinary']['R18'])} → {cost(m['scenario_means']['ordinary']['R19'])}; correction: {cost(m['scenario_means']['correction']['R18'])} → {cost(m['scenario_means']['correction']['R19'])}. All unsuccessful valid attempts receive 240 seconds; invalid/unexecuted cells remain unavailable. Cost nonregression observed: {m['cost_nonregression']}. This is descriptive paired engineering evidence, not a population speed claim. Cycle 18's historical cost gate remains failed; the prospective Cycle 19 objective is functional delivery within unchanged budgets.",
        "",
        f"The frozen harness's charged completion field ends at the final native probe. Its separate seconds field includes cleanup; both are checked against 240 seconds in the report. Cleanup-inclusive penalized means, R18 → R19, are {cost(m['cleanup_inclusive_penalized_means']['R18'])} → {cost(m['cleanup_inclusive_penalized_means']['R19'])} seconds. All fifteen main attempts stayed within that full wall-time bound. All captured answer envelopes stayed at or below 4,997 characters; transcript timestamp prefixes are outside the serialized JSON envelope. Recovery and local delivery each used twelve page requests and three verification requests; recovery still needed revalidation after its restart. Concurrent delivery used seven page requests and three verification requests, including the stale-cursor check. Per-run helper, intake, model-iteration and native-cost counters remain separate in the machine-readable main report.",
        "",
        "The concurrent development rehearsal passed at 24 calls. The original sixteen-candidate local rehearsal delivered two correct prefixes and stopped INCOMPLETE at 22 calls when three slots could not cover three pages, verification and send. That failure is preserved. A separately authored four-candidate case verified the same local-only native path before the final journey was frozen; no third rehearsal was run. Large and small cases remain in both reference cohorts.",
        "",
        f"Fresh detached suite: {validation['full_suite'].get('status', 'UNAVAILABLE')}, {validation['full_suite'].get('passed', 0)}/{validation['full_suite'].get('tests', 0)} tests passed. Component source counts: { {s: r['sources'] for s, r in component.items()} }. Pinned asset/raw-score verification is retained in [validation](cycle-19-validation.json), together with fresh/evicted neural checks, parity, faults and every diagnostic. Two initial observer failures, one query-bound fault, the initial readback failure and both unit-fixture errors were retained before their bounded follow-ups.",
        "",
        f"Resource peak sampled aggregate RSS: {res['peak_aggregate_sampled_rss_bytes'] / 1024**3:.3f} GiB; maximum retained sample gap: {res['maximum_sampling_gap_seconds']:.3f} seconds. Registered CPU: {res['registered_cpu_seconds']:.1f} seconds. Fits, paid API and GPU spend: zero. Detailed [resource ledger](cycle-19-resources.json), [native/neural counters](cycle-19-compute-costs.json), and [main costs/intake accounting](cycle-19-main-results.json) retain failures, unavailable detailed counters for untraced tests, and nested timing caveats.",
        "",
        "Independent reviews remain zero. The unchanged pilot has 20 standalone messages, 10 sequences, 30 groups and 168 visible turns. Authored/exposed fixtures, deterministic local completion transport, shared installed assets and uncontrolled external host load limit the conclusions. No ontology promotion, deployment or default change is implied.",
        "",
        "See [architecture audit](cycle-19-architecture-audit.md), [native contract](cycle-19-atom-contract.md), [work packages and gates](cycle-19-package-matrix.md), and [reproduction](cycle-19-reproduction.md).",
    ]
    (PUBLIC / "cycle-19-results.md").write_text("\n".join(lines) + "\n")
    lines = [
        "# Cycle 19 work packages and gates",
        "",
        "| Gate | Outcome | Requirement |",
        "|---|---|---|",
    ]
    lines += [f"| {k} | {v['status']} | {v['meaning']} |" for k, v in gates.items()]
    lines += [
        "",
        f"Research runtime qualified: {runtime}. Research semantics qualified: {semantic}. Independent validation remains blocked. Functional qualification and historical cost qualification are distinct.",
        "",
        "WP01 shared resolver and guarded native metadata: implemented and evaluated by reference/fault cohorts. WP02 admission/handoff: implemented through production main/channel/tool paths. WP03 withdrawal: traced without a speculative repair, with both accumulated-history confirmations retained. WP04 complete coverage: actual failed transitions and blocked suffixes stay explicit. Engineering completion can include failed research gates.",
        "",
        "[Results](cycle-19-results.md) · [Numeric gates](cycle-19-gates.json) · [Reproduction](cycle-19-reproduction.md)",
    ]
    (PUBLIC / "cycle-19-package-matrix.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
