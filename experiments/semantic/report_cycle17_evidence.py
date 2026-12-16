"""Read-only numeric reporting; acceptance decisions use frozen gate definitions."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from .cycle17_common import ROOT, PUBLIC
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle16_check import semantic_answers, check as whole_event_check


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )


def candidate_inventory(row):
    expected = {s["occurrence"]: s for s in row.get("alternatives") or []}
    result = []
    for record in row["native"]["records"].values():
        if record["kind"] != "contextual_binding":
            continue
        d = record["value"]
        spec = expected.get(d["occurrence"])
        if spec is None:
            continue
        retained = set(d.get("candidates", []))
        wanted = set(spec["eligible"])
        result.append(
            dict(
                occurrence=d["occurrence"],
                eligible_metadata_available="eligible" in d,
                legacy_retained_candidates=sorted(retained),
                expected_eligible_not_in_retained=sorted(wanted - retained),
                retained_outside_expected=sorted(retained - wanted),
                scope="Direct comparison of actual retained inventory; legacy candidate membership is not inferred eligibility.",
            )
        )
    return result


def worker(path):
    value = read(path)
    rows = value["records"]
    return dict(
        profile=value["profile"],
        scenarios=len({r["scenario"] for r in rows}),
        prefixes=len(rows),
        native_correct=sum(r["native_check"]["correct"] for r in rows),
        faithful=sum(r["delivery_fidelity"] for r in rows),
        whole_event_correct_against_declared_expectations=sum(
            whole_event_check(r["native"], r["expected"])["correct"] for r in rows
        ),
        metadata_unavailable_prefixes=sum(
            bool(r["native_check"].get("metadata_unavailable")) for r in rows
        ),
        interpretation="New-contract expectations include intentional source/recovery changes. Missing v17 metadata is separate from the retained legacy candidate list; no eligibility is inferred from gold or S.",
        useful=sum(
            r["native_check"]["correct"]
            and r["delivery_fidelity"]
            and r["job"]["status"] == "done"
            and not r["failure"]
            for r in rows
        ),
        rows=[
            {
                k: r.get(k)
                for k in [
                    "case",
                    "native_check",
                    "delivered_check",
                    "job",
                    "failure",
                    "restart",
                    "alternatives",
                ]
            }
            | dict(
                candidate_inventory=candidate_inventory(r),
                eligible_errors=dict(
                    available=not bool(r["native_check"].get("metadata_unavailable")),
                    missing=r["native_check"].get("missing_candidates")
                    if not r["native_check"].get("metadata_unavailable")
                    else None,
                    spurious=r["native_check"].get("spurious_candidates")
                    if not r["native_check"].get("metadata_unavailable")
                    else None,
                ),
                calls=len(r["pages"]),
                max_envelope=max((p["characters"] for p in r["pages"]), default=None),
                seconds=r["seconds"],
                actual_bindings=[
                    v["value"]
                    for v in r["native"]["records"].values()
                    if v["kind"] == "contextual_binding"
                ],
                active_supports=[
                    v["value"]["support"]
                    for v in r["native"]["records"].values()
                    if v["kind"] == "evidence" and v["value"]["active"]
                ],
            )
            for r in rows
        ],
        raw_receipt_sha256=sha(path),
    )


def components(path):
    value = read(path)
    rows = value["records"]
    arms = {a: {r["id"]: r for r in rows if r["arm"] == a} for a in ["R", "S"]}
    ids = sorted(set(arms["R"]) & set(arms["S"]))
    historical = (
        ROOT.parent
        / "cycle-16"
        / (
            "acceptance-components"
            if value["split"] == "regression"
            else "development-components-composition"
        )
        / "results.json"
    )
    old = (
        {
            r["id"]: r
            for r in read(historical)["records"]
            if r["arm"] == "reference-composition"
        }
        if historical.exists()
        else {}
    )
    return dict(
        sources=len(ids),
        split=value["split"],
        summary=value["summary"],
        identical_R_S_components=sum(
            arms["R"][i]["native_predictions"] == arms["S"][i]["native_predictions"]
            for i in ids
        ),
        unchanged_R_S_global_controls=sum(
            arms["R"][i]["controls"] == arms["S"][i]["controls"] for i in ids
        ),
        historical_sources_matched=len(set(old) & set(ids)),
        R_matches_published_selected=sum(
            arms["R"][i]["native_predictions"] == old[i]["native_predictions"]
            and arms["R"][i]["controls"] == old[i]["controls"]
            for i in ids
            if i in old
        ),
        failures=[
            dict(id=r["id"], arm=r["arm"], failure=r["failure"], pending=r["pending"])
            for r in rows
            if r["failure"] or r["pending"]
        ],
        forwards=value["forwards"],
        tokens=value["tokens"],
        scope="Compatible component projection, not full reference/recovery quality; fixed exposed sources, no new significance claim",
    )


def success(r):
    return bool(
        r
        and r.get("status") == "PASS"
        and (r.get("native_check") or {}).get("correct")
        and (r.get("delivered_check") or {}).get("correct")
        and r.get("delivery_fidelity")
        and r.get("charged_completion_seconds") is not None
        and r["charged_completion_seconds"] <= 240
        and r.get("max_tool_seconds") is not None
        and r["max_tool_seconds"] < 5
    )


def main_results(lock):
    cells = []
    raw = {}
    for cell in lock["main_schedule"]:
        name = cell["name"]
        path = ROOT / name / "results.json"
        r = read(path) if path.exists() else None
        raw[name] = r
        valid_path = ROOT / (name + "-validity.json")
        valid = read(valid_path) if valid_path.exists() else dict(valid=False)
        measurement = bool(
            r
            and all(
                k in r.get("stamps", {}) for k in ["trial_started", "cleanup_completed"]
            )
            and r.get("sources_unchanged")
        )
        expected_profile = lock["profiles"][cell["arm"]]["id"]
        valid["valid"] = bool(
            valid.get("valid")
            and measurement
            and (r.get("profile") or {}).get("id") == expected_profile
        )
        fields = [
            "status",
            "arm",
            "scenario",
            "warm",
            "runtime_revision",
            "tool_calls",
            "core_calls",
            "max_tool_seconds",
            "charged_completion_seconds",
            "native_complete_seconds",
            "first_complete_native_seconds",
            "first_native_correct_seconds",
            "first_faithful_delivered_seconds",
            "first_useful_delivered_seconds",
            "native_check",
            "delivered_check",
            "delivery_fidelity",
            "prefix_checks",
            "journey_prefix_fidelity",
            "restart",
            "stale_cursor_seen",
            "correction_in_flight",
            "correction_support_audit",
            "terminal_exact",
            "jobs",
            "main_exit_code",
            "stamps",
            "seconds",
            "errors",
            "consumer_errors",
            "retries",
            "sources_unchanged",
            "cpu_affinity",
            "load_processes",
        ]
        row = dict(
            cell=cell,
            result={k: r.get(k) for k in fields} if r else None,
            validity=valid,
            correct_complete=success(r),
            penalized_cost=(r["charged_completion_seconds"] if success(r) else 240)
            if valid["valid"]
            else None,
            receipt_sha256=sha(path) if path.exists() else None,
        )
        if r:
            calls = r.get("planned_calls", [])
            row["call_counts"] = dict(
                by_action=dict(Counter(c["action"] for c in calls)),
                explicitly_marked_readiness=sum(
                    bool(c.get("readiness")) for c in calls
                ),
                answer_continuations=sum(
                    c["action"] == "answers" and bool(c.get("continuation"))
                    for c in calls
                ),
            )
        requests = ROOT / name / "requests.json"
        pages = []
        if r and requests.exists():
            plan = {c["id"]: c for c in r["planned_calls"]}
            seen = {}
            for req in read(requests):
                for item in req["payload"].get("messages", []):
                    if item.get("role") == "tool":
                        seen.setdefault(
                            item.get("tool_call_id"), str(item.get("content", ""))
                        )
            for cid, text in seen.items():
                if plan.get(cid, {}).get("action") == "answers":
                    payload = text[text.find("{") :]
                    pages.append(
                        dict(
                            call_id=cid,
                            envelope_characters=len(payload),
                            step_observation_characters=len(text),
                        )
                    )
            if any(p["envelope_characters"] > 5000 for p in pages):
                row["correct_complete"] = False
                row["penalized_cost"] = 240 if valid["valid"] else None
        row["answer_pages"] = pages
        cells.append(row)
    pairs = []
    for pair in range(6):
        parts = [r for r in cells if r["cell"].get("pair") == pair]
        by = {r["cell"]["arm"]: r for r in parts}
        b, r = by["B"], by["R"]
        both = all(x["correct_complete"] and x["validity"]["valid"] for x in [b, r])
        docs = (
            {
                a: read(ROOT / x["cell"]["name"] / "consumer-current.json")
                for a, x in by.items()
            }
            if both
            else {}
        )
        pairs.append(
            dict(
                pair=pair,
                scenario=b["cell"]["scenario"],
                order=[x["cell"]["arm"] for x in parts],
                valid=b["validity"]["valid"] and r["validity"]["valid"],
                B=b["penalized_cost"],
                R=r["penalized_cost"],
                both_correct_complete=both,
                charged_ratio_R_over_B=(
                    r["result"]["charged_completion_seconds"]
                    / b["result"]["charged_completion_seconds"]
                )
                if both
                else None,
                strict_delivered_document_equal=docs["B"] == docs["R"]
                if both
                else None,
                whole_answer_projection_equal=semantic_answers(docs["B"])
                == semantic_answers(docs["R"])
                if both
                else None,
            )
        )
    valid = all(p["valid"] for p in pairs)
    costs = {a: mean(p[a] for p in pairs) for a in ["B", "R"]} if valid else None
    scenarios = (
        {
            s: {a: mean(p[a] for p in pairs if p["scenario"] == s) for a in ["B", "R"]}
            for s in ["ordinary", "correction"]
        }
        if valid
        else None
    )
    benefit = 1 - costs["R"] / costs["B"] if valid else None
    Rpassed = sum(
        r["correct_complete"] and r["validity"]["valid"]
        for r in cells
        if r["cell"]["arm"] == "R"
    )
    Spassed = sum(
        r["correct_complete"] and r["validity"]["valid"]
        for r in cells
        if r["cell"]["arm"] == "S"
    )
    outcome_counts = {}
    for arm in ["B", "R", "S"]:
        rows = [r for r in cells if r["cell"]["arm"] == arm]
        results = [r["result"] for r in rows if r["result"] is not None]
        outcome_counts[arm] = dict(
            required_runs=len(rows),
            receipts=len(results),
            valid_attempts=sum(r["validity"]["valid"] for r in rows),
            clean_main_exits=sum(r.get("main_exit_code") == 0 for r in results),
            native_checks_available=sum(
                r.get("native_check") is not None for r in results
            ),
            native_correct=sum(
                bool((r.get("native_check") or {}).get("correct")) for r in results
            ),
            delivered_checks_available=sum(
                r.get("delivered_check") is not None for r in results
            ),
            reconstructed_correct=sum(
                bool((r.get("delivered_check") or {}).get("correct")) for r in results
            ),
            faithful_reconstruction=sum(
                r.get("delivery_fidelity") is True for r in results
            ),
            complete_required_sequence_with_all_bounds=sum(
                r["correct_complete"] and r["validity"]["valid"] for r in rows
            ),
            scope="Process exit, native correctness, reconstruction and full required delivery remain separate; absent checks are unavailable, not measurements of an incorrect graph.",
        )
    return dict(
        cells=cells,
        pairs=pairs,
        outcome_counts=outcome_counts,
        valid_pairs=sum(p["valid"] for p in pairs),
        R_core_correct_complete=Rpassed,
        R_denominator=6,
        S_journeys_correct_complete=Spassed,
        S_denominator=2,
        mean_penalized_cost=costs,
        scenario_means=scenarios,
        benefit=benefit,
        measured_benefit_pass=bool(
            valid
            and Rpassed == 6
            and benefit >= 0.2
            and all(v["R"] <= v["B"] for v in scenarios.values())
        ),
        failure_penalty_seconds=240,
        missing_milestones="null, never a measured 241-second sentinel",
        inference="Six controlled pairs; no population reliability, significance or tail-latency claim",
    )


def resources():
    jobs = []
    samples = []
    cpu = {}
    cleanup = []
    events = []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        r = read(path)
        if "command" not in r:
            continue
        jobs.append(
            r
            | dict(
                receipt_sha256=sha(path),
                log_sha256=sha(path.with_suffix(".log"))
                if path.with_suffix(".log").exists()
                else None,
            )
        )
        samples += lines(path.with_suffix(".samples.jsonl"))
        for item in lines(path.with_suffix(".observations.jsonl")):
            for pid, value in item.get("cumulative_cpu_seconds", {}).items():
                cpu[pid] = max(cpu.get(pid, 0), value)
            if item.get("operation") != "process_sample":
                events.append(dict(job=r["name"], **item))
        clean = path.with_suffix(".cleanup.receipt")
        if clean.exists():
            cleanup.append(dict(job=r["name"], **read(clean)))
    value = dict(
        jobs=jobs,
        limits=read(ROOT / "resource-limits.json"),
        primary_window=read(ROOT / "primary-tier.json"),
        numerical_window=read(ROOT / "numerical-tier.json"),
        maximum_registered_rss=max(s["rss_bytes"] for s in samples),
        maximum_new_artifacts=max(s["artifact_bytes"] for s in samples),
        minimum_free_disk=min(s["free_bytes"] for s in samples),
        maximum_sampling_gap=max(s["gap_seconds"] for s in samples),
        all_retained_samples_healthy=all(s["healthy"] for s in samples),
        samples=len(samples),
        sampled_cpu_seconds=sum(cpu.values()),
        supervised_wall_seconds_sum=sum(j.get("seconds", 0) for j in jobs),
        cpu_limitations="Deduplicated observed cumulative CPU maxima; reaped/subsecond final tails, source editing, orchestration and reporting are incomplete. Sum of overlapping job wall times is not elapsed wall time.",
        api_spend_usd=0,
        paid_gpu_spend_usd=0,
        fits=0,
        cleanup=cleanup,
        monitor_observations=events,
    )
    save(PUBLIC / "cycle-17-resource-ledger.json", value)
    return value


def trace_costs():
    results = []
    for path in sorted(ROOT.glob("*/trace.jsonl")):
        data = lines(path)
        rpc = [r for r in data if r.get("phase") == "native_rpc"]
        native = lines(path.parent / "native-trace.jsonl")
        phases = Counter(r.get("phase") for r in native)
        sites = defaultdict(lambda: [0, 0.0])
        for r in rpc:
            k = " | ".join([r["method"], *r.get("callsite", [])[-2:]])
            sites[k][0] += 1
            sites[k][1] += r["seconds"]
        forward = {}
        tokens = {}
        for r in data:
            if r.get("phase") == "progress":
                forward[r["pid"]] = max(forward.get(r["pid"], 0), r.get("forwards", 0))
                tokens[r["pid"]] = max(tokens.get(r["pid"], 0), r.get("tokens", 0))
        dynamic = lines(path.parent / "dynamic-trace.jsonl")
        parent = lines(path.parent / "dynamic-lifetimes.jsonl")
        categories = defaultdict(
            lambda: dict(count=0, process_seconds=0.0, import_startup_seconds=0.0)
        )
        for r in dynamic:
            d = categories[r["function"]]
            d["count"] += 1
            d["process_seconds"] += r["seconds"]
            d["import_startup_seconds"] += r["import_startup_seconds"]
        results.append(
            dict(
                attempt=path.parent.name,
                native_rpc_calls=len(rpc),
                rpc_seconds=sum(r["seconds"] for r in rpc),
                rpc_failures=sum(not r["ok"] for r in rpc),
                native_phase_counts=phases,
                native_phase_seconds={
                    p: sum(
                        v
                        for r in native
                        if r.get("phase") == p
                        for v in [
                            r.get(
                                "seconds",
                                r.get(
                                    "execution_seconds",
                                    r.get("execute_receive_decode_seconds"),
                                ),
                            )
                        ]
                        if v is not None
                    )
                    if any(
                        r.get("phase") == p
                        and any(
                            k in r
                            for k in [
                                "seconds",
                                "execution_seconds",
                                "execute_receive_decode_seconds",
                            ]
                        )
                        for r in native
                    )
                    else None
                    for p in phases
                },
                call_sites=[
                    dict(site=k, calls=v[0], seconds=v[1])
                    for k, v in sorted(sites.items(), key=lambda x: -x[1][1])
                ],
                observed_forwards=sum(forward.values()) if forward else None,
                observed_tokens=sum(tokens.values()) if tokens else None,
                helper_categories=dict(categories),
                helper_parent_calls=len(parent),
                helper_parent_seconds=sum(r["seconds"] for r in parent)
                if parent
                else None,
                trace_sha256=sha(path),
                counter_scope="Nested intervals; do not sum RPC/native/helper durations. Progress counters may miss interrupted tails; absent counters are unknown.",
            )
        )
    diagnostics = {
        p.parent.name: read(p) for p in ROOT.glob("diagnostic-*/results.json")
    }
    for d in diagnostics.values():
        d.pop("source_hashes", None)
    save(
        PUBLIC / "cycle-17-costs.json",
        dict(
            attempts=results,
            diagnostics=diagnostics,
            trace_scope="Correlated client/server IDs, native evaluation and journal phases. Small ABBA query check retains large OS/scheduling variation; its average cannot establish negligible full-workload overhead.",
        ),
    )


def main():
    lock = read(PUBLIC / "cycle-17-selection.json")
    workers = {
        p.parent.name: worker(p)
        for p in ROOT.glob("*/results.json")
        if p.parent.name.startswith(
            ("development-", "acceptance-", "verification-R2-legacy")
        )
        and "records" in read(p)
        and read(p)["records"]
        and "native_check" in read(p)["records"][0]
    }
    save(PUBLIC / "cycle-17-worker-results.json", workers)
    comp = {p.parent.name: components(p) for p in ROOT.glob("*components/results.json")}
    save(PUBLIC / "cycle-17-components.json", comp)
    main_data = main_results(lock)
    save(PUBLIC / "cycle-17-main-results.json", main_data)
    validation = {
        p.parent.name: read(p)
        for p in ROOT.glob("verification-*/results.json")
        if "records" not in read(p)
    }
    save(PUBLIC / "cycle-17-validation.json", validation)
    rehearsals = {
        p.parent.name: {
            k: v
            for k, v in read(p).items()
            if k not in {"source_hashes_at_start", "planned_calls", "profile"}
        }
        for p in ROOT.glob("development-main-*/results.json")
    }
    resource = resources()
    trace_costs()
    failures = []
    for name, value in workers.items():
        failures += [
            dict(attempt=name, **r)
            for r in value["rows"]
            if not r["native_check"]["correct"]
            or r["failure"]
            or r["job"]["status"] != "done"
        ]
    save(
        PUBLIC / "cycle-17-failure-census.json",
        dict(
            jobs=[j for j in resource["jobs"] if j["status"] != "COMPLETED"],
            worker_failures=failures,
            main_failures=[r for r in main_data["cells"] if not r["correct_complete"]],
            development_main_rehearsals=rehearsals,
            policy="All attempts retained, including two failed rehearsals and pre-freeze faults. No acceptance reruns or replacement fixtures.",
        ),
    )
    diagnostics = {
        p.parent.name: read(p) for p in ROOT.glob("diagnostic-*/results.json")
    }
    equivalent = diagnostics.get("diagnostic-5-R2-trace", {}).get(
        "semantic_sha256"
    ) == diagnostics.get("diagnostic-1-B-trace", {}).get("semantic_sha256") and bool(
        diagnostics.get("diagnostic-5-R2-trace")
    )
    Rlegacy = workers.get("verification-R2-legacy", {})
    Sdevelopment = workers.get("development-S-six-final", {})
    Svariants = workers.get("acceptance-S-variants", {})
    Snew = {
        k: Sdevelopment.get(k, 0) + Svariants.get(k, 0)
        for k in ["prefixes", "native_correct", "useful"]
    }
    preservation = (
        equivalent
        and Rlegacy.get("native_correct") == 47
        and Rlegacy.get("faithful") == 47
        and validation.get("verification-R-parity", {}).get("parity") is True
        and all(
            p["whole_answer_projection_equal"]
            for p in main_data["pairs"]
            if p["both_correct_complete"]
        )
    )
    runtime_integrity = validation.get("verification-R-faults", {}).get(
        "status"
    ) == "PASS" and any(
        j["name"] == "fresh-full-suite" and j["status"] == "COMPLETED"
        for j in resource["jobs"]
    )
    Scomplete = Snew.get("native_correct") == 60 and Snew.get("useful") == 60
    alternative_correctness = (
        Scomplete
        and validation.get("verification-S-controls", {}).get("status") == "PASS"
    )
    recovery_correctness = (
        all(
            w.get("whole_event_correct_against_declared_expectations") == 30
            for w in [Sdevelopment, Svariants]
        )
        and workers.get("development-S-legacy", {}).get("native_correct") == 47
        and validation.get("verification-S-revisions", {}).get("status") == "PASS"
        and read(PUBLIC / "cycle-17-dependency-audit.json").get("status") == "PASS"
    )
    native_integrity = (
        runtime_integrity
        and all(
            validation.get(name, {}).get("status") == "PASS"
            for name in [
                "verification-S-revisions",
                "verification-S-faults",
                "verification-S-neural",
                "verification-S-assets",
                "verification-S-controls",
            ]
        )
        and validation.get("verification-S-parity", {}).get("parity") is True
        and read(PUBLIC / "cycle-17-dependency-audit.json").get("status") == "PASS"
        and all(
            comp.get(name, {}).get(field) == count
            for name, count in [
                ("development-components", 48),
                ("acceptance-components", 54),
            ]
            for field in [
                "identical_R_S_components",
                "unchanged_R_S_global_controls",
                "R_matches_published_selected",
            ]
        )
    )
    gates = dict(
        runtime_semantic_preservation=preservation,
        runtime_integrity=runtime_integrity,
        reliable_R_execution=main_data["R_core_correct_complete"] == 6,
        measured_runtime_benefit=main_data["measured_benefit_pass"],
        alternatives_and_recovery=Scomplete,
        alternative_correctness=alternative_correctness,
        recovery_correctness=recovery_correctness,
        recovery_scope="Declared native lifecycle transitions, original-source history/withdrawal and dependency paths; candidate inventories and delivered main journeys have separate gates.",
        new_worker_prefixes=Snew,
        isolated_R2_legacy_prefixes=Rlegacy.get("prefixes"),
        isolated_R2_legacy_correct=Rlegacy.get("native_correct"),
        native_integrity_and_regression=native_integrity,
        delivered_S_lifecycle=main_data["S_journeys_correct_complete"] == 2,
        independent_evidence="BLOCKED_ANNOTATION",
        reviewed_messages=0,
        reviewed_sequences=0,
        defaults_enabled=False,
        permanent_promotion=False,
    )
    retainR = (
        preservation
        and runtime_integrity
        and gates["reliable_R_execution"]
        and gates["measured_runtime_benefit"]
    )
    gates["retained"] = (
        "S"
        if retainR and Scomplete and gates["delivered_S_lifecycle"] and native_integrity
        else "R"
        if retainR
        else "B"
    )
    save(PUBLIC / "cycle-17-gates.json", gates)
    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
