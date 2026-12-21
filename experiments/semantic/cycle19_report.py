"""Cycle 19 numerical evidence reduction; no acceptance selection or inference."""

import json
from pathlib import Path
from statistics import mean
from collections import Counter
from .cycle19_common import ROOT, PUBLIC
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


def mains():
    cells = []
    for cell in schedule():
        name = cell["name"]
        result = read(ROOT / name / "results.json", {})
        validity = read(ROOT / f"{name}-validity.json", {})
        final = terminal(ROOT / name / "responses.jsonl")
        valid = validity.get("valid") is True
        complete = bool(
            valid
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
    )


def worker(path):
    data = read(path / "results.json", {})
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
    return dict(
        profile_id=data.get("profile", {}).get("id")
        if isinstance(data.get("profile"), dict)
        else data.get("profile"),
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
        source_sha256=sha(path / "results.json") if data else None,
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
    return dict(
        rpcs=dict(methods),
        native_evaluations=dict(evaluations),
        cumulative_rpc_seconds=rpc_seconds,
        cumulative_native_evaluation_seconds=evaluation_seconds,
        cumulative_readiness_wait_seconds=wait_seconds,
        readiness_probes=probes,
        malformed_trace_lines=malformed,
        interpretation="Nested/overlapping spans are descriptive; do not add them to charged completion time.",
    )


def cohort_summary(name):
    path = ROOT / name
    raw = read(path / "results.json", {})
    result = worker(path)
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
    failed = raw.get("failures", [])
    blocked = raw.get("blocked", [])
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
        status="PASS"
        if planned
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


def resources():
    jobs = {}
    cpu = {}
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
        resource_failures={
            n: r.get("failure") for n, r in jobs.items() if r.get("failure")
        },
        fits=0,
        paid_api_usd=0,
        paid_gpu_usd=0,
        window=read(PUBLIC / "cycle-19-resource-plan.json"),
    )


def main():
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
    component = {
        split: components(ROOT / f"components-{split}")
        for split in ["development", "regression"]
    }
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
    reference = all(
        cohorts[n]["status"] == "PASS"
        for n in [
            "acceptance-reference_development-S19",
            "acceptance-reference_variants-S19",
        ]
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
            "PASS" if history and job("verification-faults-S19") else "FAIL",
            "Recovery/evidence integrity including accumulated history",
        ),
        "G3": (
            "PASS"
            if job("diagnostic-4-admission-ordering")
            and validation["full_suite"].get("status") == "PASS"
            else "FAIL",
            "Durable admission, coherent readiness, bounded transport and receipt controls",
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
            "PASS" if all(r["status"] == "PASS" for r in s19) else "FAIL",
            "Complete S19 worker cohorts with no hidden failed transitions",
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
            else "PENDING_PUBLICATION",
            "Reports, manifests, clean tree and matching Git/API publication",
        ),
    }
    gates = {k: dict(status=v[0], meaning=v[1]) for k, v in values.items()}
    runtime = all(gates[g]["status"] == "PASS" for g in ["G2", "G3", "G4", "G7", "G8"])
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
    lines = [
        "# Cycle 19 — native reference resolution and complete contextual delivery",
        "",
        f"R19 completes {m['successes']['R19']}/6 core workflows across {m['valid_pairs']}/6 valid runtime pairs. S19 completes {m['journeys']['inherited_complete']}/2 inherited journeys and {m['journeys']['local_complete']}/1 new local-only journey. Research runtime qualification: **{runtime}**; S19 qualification: **{semantic}**. Defaults remain off and v16 remains the semantic fallback.",
        "",
        "S19 shares one native resolver across initial binding, clarification and recovery. Typed current role projections and occurrence epochs distinguish active mappings from historical references; supported local-only identities can clarify without fabrication or global equality. R19 performs one bounded normal channel intake when a requested message is absent, acknowledges the immutable admitted payload, and keeps admission separate from semantic readiness.",
        "",
        "The old withdrawal timeout did not reproduce in the frozen fresh/38-prefix diagnostic. No timeout or dependency optimization was introduced. Two full post-freeze history attempts provide separate evidence below; the historical failure remains recorded.",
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
        "History confirmation 1 supplies the sixty distinct historical coverage checkpoints; confirmation 2 is a separate required attempt, not sixty new examples. Inventory-bearing checkpoints, exact candidate sets/order/versions, accepted bindings, completeness and delivered fidelity appear in [cohort accounting](cycle-19-cohort-results.json). S18 control failures retain their dependent blocked suffixes while later independent sequences continue.",
        "",
        f"Paired penalized mean seconds: {m['mean_penalized_seconds']}. Scenario means: {m['scenario_means']}. All unsuccessful valid attempts receive 240 seconds; invalid/unexecuted cells remain unavailable. Cost nonregression observed: {m['cost_nonregression']}. This is descriptive paired engineering evidence, not a population speed claim. Cycle 18's historical cost gate remains failed; the prospective Cycle 19 objective is functional delivery within unchanged budgets.",
        "",
        "The concurrent development rehearsal passed at 24 calls. The original sixteen-candidate local rehearsal delivered two correct prefixes and stopped INCOMPLETE at 22 calls when three slots could not cover three pages, verification and send. That failure is preserved. A separately authored four-candidate case verified the same local-only native path before the final journey was frozen; no third rehearsal was run. Large and small cases remain in both reference cohorts.",
        "",
        f"Final fresh-suite result: {validation['full_suite']}. Component source counts: { {s: r['sources'] for s, r in component.items()} }. Pinned asset/raw-score verification is retained in [validation](cycle-19-validation.json), together with fresh/evicted neural checks, parity, faults and every diagnostic. Two initial observer failures and one query-bound fault were retained before their bounded follow-ups.",
        "",
        f"Resource peak sampled aggregate RSS: {res['peak_aggregate_sampled_rss_bytes'] / 1024**3:.3f} GiB; maximum retained sample gap: {res['maximum_sampling_gap_seconds']:.3f} seconds. Registered CPU: {res['registered_cpu_seconds']:.1f} seconds. Fits, paid API and GPU spend: zero. Detailed [resource ledger](cycle-19-resources.json) and [main costs/intake accounting](cycle-19-main-results.json) retain failures and nested timing caveats.",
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
