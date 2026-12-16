"""Render final prose from retained numeric receipts, without changing outcomes."""

import json
from .cycle17_common import PUBLIC, ROOT


def read(name):
    return json.loads((PUBLIC / (name + ".json")).read_text())


def show(v):
    return "unavailable" if v is None else f"{v:.2f}"


def failure_description(row):
    result = row["result"]
    if result is None:
        return "unavailable"
    details = list(result.get("errors") or []) + list(
        result.get("consumer_errors") or []
    )
    if row["cell"]["arm"] in {"B", "R"} and result.get("core_calls") != 10:
        details.append(f"{result.get('core_calls')} of 10 required core actions")
        if result.get("core_calls") == 9:
            details.append("required final completion send not issued")
    details.append(f"{result.get('tool_calls')} tool calls")
    counts = row.get("call_counts", {})
    if counts.get("explicitly_marked_readiness"):
        details.append(f"{counts['explicitly_marked_readiness']} added readiness polls")
    if result.get("charged_completion_seconds") is not None:
        details.append(
            f"recorded charged boundary {show(result['charged_completion_seconds'])} s"
        )
    if row["cell"]["arm"] == "S":
        details.append(
            f"{sum(bool(c.get('correct')) for c in result.get('prefix_checks', []))} earlier prefixes delivered correctly"
        )
        if result.get("stale_cursor_seen"):
            details.append("stale cursor rejected; final current delivery incomplete")
    for label, key in [("native", "native_check"), ("delivered", "delivered_check")]:
        check = result.get(key)
        details.append(
            f"{label} correctness: {check.get('correct') if check else 'unavailable'}"
        )
    if result.get("max_tool_seconds") is not None and result["max_tool_seconds"] >= 5:
        details.append("five-second helper lifetime exceeded")
    if (
        result.get("charged_completion_seconds") is not None
        and result["charged_completion_seconds"] > 240
    ):
        details.append("240-second charged boundary exceeded")
    return "; ".join(details)


def main():
    g = read("cycle-17-gates")
    m = read("cycle-17-main-results")
    w = read("cycle-17-worker-results")
    r = read("cycle-17-resource-ledger")
    validation = read("cycle-17-validation")
    tracing = read("cycle-17-costs")["diagnostics"].get(
        "diagnostic-6-tracing-followup", {}
    )
    tracing_note = (
        f"The eight-block follow-up toggled both client and owner/server instrumentation under fixed load. Mean OFF/ON time: {show(tracing['means']['False'])}/{show(tracing['means']['True'])} seconds; observed change: {show(100 * tracing['ratio'])}%. Semantic output equality: {tracing['semantic_equal']}. This measures only the small query workload; it does not establish full-warmup overhead. Raw blocks and the plan saved before execution are retained."
        if tracing
        else "The tracing follow-up is unavailable; negligible overhead is not established."
    )
    dev = w["development-S-six-final"]
    sealed = w.get("acceptance-S-variants", {})
    worker_table = "\n".join(
        f"| {label} | {w[key]['native_correct']}/{w[key]['prefixes']} | {w[key]['whole_event_correct_against_declared_expectations']}/{w[key]['prefixes']} | {w[key]['metadata_unavailable_prefixes']} |"
        for label, key in [
            ("R development", "development-R-new"),
            ("S development", "development-S-six-final"),
            ("R sealed variants", "acceptance-R-variants"),
            ("S sealed variants", "acceptance-S-variants"),
        ]
    )
    cost = m["mean_penalized_cost"]
    scenarios = m["scenario_means"]
    table = "\n".join(
        f"| {p['pair']} | {p['scenario']} | {''.join(p['order'])} | {show(p['B'])} | {show(p['R'])} | {p['both_correct_complete']} | {show(p['charged_ratio_R_over_B'])} |"
        for p in m["pairs"]
    )
    failure_table = (
        "\n".join(
            f"| {row['cell']['name']} | {failure_description(row)} |"
            for row in m["cells"]
            if not row["correct_complete"]
        )
        or "| None | All required main runs passed |"
    )
    journey_table = "\n".join(
        f"| {row['cell']['scenario']} | {show((row['result'] or {}).get('charged_completion_seconds'))} | {(row['result'] or {}).get('tool_calls', 'unavailable')} | {'PASS' if row['correct_complete'] else 'FAIL'} |"
        for row in m["cells"]
        if row["cell"]["arm"] == "S"
    )
    tests = next((x for x in r["jobs"] if x["name"] == "fresh-full-suite"), {})
    testlog = ROOT / "jobs/fresh-full-suite.log"
    testline = (
        next(
            (
                line
                for line in reversed(testlog.read_text().splitlines())
                if "passed" in line
            ),
            "unavailable",
        )
        if testlog.exists()
        else "unavailable"
    )
    retained = {
        "B": "The opt-in published baseline is retained. The implemented runtime and revision treatments remain available for research, but did not satisfy the required research gates.",
        "R": "R2 is retained for research. S remains an opt-in experimental treatment because it did not satisfy the full revision contract.",
        "S": "S is retained for research under the declared narrow contract.",
    }[g["retained"]]
    isolated_legacy = (
        f"{g['isolated_R2_legacy_correct']}/{g['isolated_R2_legacy_prefixes']}"
        if g.get("isolated_R2_legacy_prefixes") is not None
        else "unavailable"
    )
    parity = {
        arm: validation.get(f"verification-{arm}-parity", {}).get(
            "parity", "unavailable"
        )
        for arm in ["R", "S"]
    }
    text = f"""# Cycle 17 results

{retained} Defaults and permanent promotion remain off. The semantic/evaluator freeze is `4f4f2772a84f63aabdbef0b32e09732aedd0cda3`; no semantic source, expectation or evaluator changed after it.

R completed **{m["R_core_correct_complete"]}/6** required main runs correctly and faithfully within the call/time bounds. S completed **{m["S_journeys_correct_complete"]}/2** lifecycle journeys. These are separate denominators. Valid matched pairs: **{m["valid_pairs"]}/6**. Mean penalized cost B/R: **{show(cost["B"]) if cost else "unavailable"} / {show(cost["R"]) if cost else "unavailable"} seconds**; measured benefit: **{show(100 * m["benefit"]) if m["benefit"] is not None else "unavailable"}%**. The combined reliability/benefit gate is **{"PASS" if m["measured_benefit_pass"] else "FAIL"}**.

| Pair | Scenario | Order | B cost, s | R cost, s | Both correct/complete | R/B charged-time ratio |
|---|---|---|---:|---:|---|---:|
{table}

Each correct complete run contributes measured charged time; a valid failed/incomplete attempt contributes 240 seconds. Invalid or unexecuted comparisons remain unavailable and cannot create penalty credit. Ratios apply only to pairs where both completed correctly. Scenario means: `{json.dumps(scenarios, sort_keys=True)}`. Raw times, milestones, calls, page lengths, semantic/fidelity results and failures are in [main receipts](cycle-17-main-results.json). Startup, full warmup, waits, reconstruction and clean main exit are charged; teardown is separate. This is a fixed engineering comparison, not a population reliability or tail-latency estimate. The local deterministic transport does not measure live generative quality.

| Incomplete or failed main run | Recorded outcome |
|---|---|
{failure_table}

| S journey | Recorded charged boundary, s | Tool calls | Complete required delivery |
|---|---:|---:|---|
{journey_table}

S passed **{dev["native_correct"]}/{dev["prefixes"]} development prefixes** and **{sealed.get("native_correct", "unavailable")}/{sealed.get("prefixes", "unavailable")} sealed-variant prefixes** under the new complete contract. Development's whole-event checks passed {dev["whole_event_correct_against_declared_expectations"]}/30. The two failed prefixes in each cohort concern the long name list: each development prefix has fourteen missing and one spurious alternative; each sealed prefix has fifteen missing and one spurious alternative. Admission completeness and candidate dependency-version checks also fail. The fixed parser/reference rules do not recover the authored inventory. The synthetic native-policy test verifies the sixteen-candidate bound independently; it does not repair that extraction failure. The original expectations and all failed attempts are retained.

| Worker cohort | Complete new contract | Whole-event projection against new expectations | Prefixes missing required metadata |
|---|---:|---:|---:|
{worker_table}

The whole-event projection excludes the new alternative/progress checks and includes the declared changes to original-source attribution and recovery. R's missing metadata cannot be interpreted as a known incorrect eligible set. Differences on the projection separately expose lifecycle and source-attribution behavior under the new expectations.

Both historical-profile R and contract-adapted S preserved 47/47 legacy prefixes across 36 scenarios in development. Isolated pinned-R2 verification: **{isolated_legacy}**. S's intended changes preserve the original source through clarification and restore ambiguity after clarification-only withdrawal; the old C16 zero-answer receipt is unchanged. Current source withdrawal never authorizes resurrection. Candidate metadata unavailable under R is reported separately from whole-event errors and its actual retained candidate list; no eligibility is copied from S or gold. See [worker receipts](cycle-17-worker-results.json).

The 48 development and 54 exposed regression sources preserve compatible head/argument/role/grouping outputs and global selection/identity controls, including exact comparison with the published selected baseline. These component safeguards do not measure alternative-set or recovery quality. The existing model/parser/encoder assets and 128 raw-score rows are unchanged; no fitting, ontology expansion or calibration was performed. [Components](cycle-17-components.json), [validation](cycle-17-validation.json).

The native lifecycle checks cover explicit pending observation, retirement of unsupported binding, preservation of same-message Support IDs and original source groups, lost-ack replay, original-source withdrawal defeating prepared recovery, history, restart/journal rebuild and PLN preservation/withdrawal. Final revision-check status: **{validation.get("verification-S-revisions", {}).get("status", "unavailable")}**. Final worker/offline exact-parity results: `{json.dumps(parity, sort_keys=True)}`, under only Delta transaction-hash and OPERATION_COST timing exclusions. Full fresh-checkout suite: **{testline}** (supervisor status `{tests.get("status", "unavailable")}`). The historical baseline suite passed 391 tests. The fresh checkout reuses installed assets and is not an independent installation.

B/R1/R2 long-workload diagnostics produced the same semantic hash, with 10,131/5,319/3,827 RPCs and 14,922/13,357/13,546 native evaluations. All retained 746 prepared operations and 1,506 journal writes. Smaller helper startup and fewer round trips are measured separately from native execution; nested durations are not summed. Prefetch lies outside the old prepare timer and may inherit its preceding operation label. The first tracing-overhead check was highly variable and does not establish negligible full-workload overhead. Any follow-up is separately labeled in [costs](cycle-17-costs.json).

{tracing_note}

Two failed main rehearsals remain visible: R1 reached the correct native correction but exhausted 240 seconds before delivery; S exhausted 24 calls after two delivered prefixes and stale-cursor rejection. Before freeze, R2 expanded the existing batch and the S journey narrowed earlier query scopes while retaining the complete final mixed-message scope. There were no further main rehearsals or acceptance retries. One development snapshot exceeded its aggregate diagnostic query bound; per-signature bounded reads repaired that harness before freeze. A profile-report serialization error is retained separately from successful asset checks. Final development/legacy receipts were reused under verified runtime hashes; six still-sealed variants per arm were then executed. [Reuse accounting](cycle-17-execution-reuse.json), [failure census](cycle-17-failure-census.json).

Maximum registered RSS: **{r["maximum_registered_rss"] / 2**30:.3f} GiB**; maximum new artifacts observed: **{r["maximum_new_artifacts"] / 2**30:.3f} GiB**; minimum free disk: **{r["minimum_free_disk"] / 2**30:.1f} GiB**; maximum retained sampling gap: **{r["maximum_sampling_gap"]:.3f} s**. Sampled CPU total: **{r["sampled_cpu_seconds"]:.1f} s**; accounting omits final/reaped tails and editing/reporting costs. Paid API/GPU spend is **$0**; local compute is not free. Absolute four/eight-hour windows were not reset. Cleanup receipts identify any remaining owned processes. [Resource ledger](cycle-17-resource-ledger.json).

Independent reviewed messages and sequences remain **zero**. Calibration, selective commitment and independent graph/query utility remain **BLOCKED_ANNOTATION**. The existing 300-dialogue packet and twenty-message/ten-sequence pilot, original labels and coordinator entry point are preserved. No reviewers were contacted. Authored prefixes, variants and repeated timings are engineering evidence, not independent natural-dialogue samples. [Handoff](cycle-17-annotation-handoff.md), [reproduction](cycle-17-reproduction.md).
"""
    (PUBLIC / "cycle-17-results.md").write_text(text)
    rows = [
        (
            "Runtime semantic preservation",
            g["runtime_semantic_preservation"],
            "Pinned B/R2 diagnostic; legacy and worker/offline checks",
        ),
        (
            "Runtime integrity",
            g["runtime_integrity"],
            "Fresh loading, malformed/error/timeout handling, guarded batches and fault receipts",
        ),
        (
            "R execution",
            g["reliable_R_execution"],
            f"{m['R_core_correct_complete']}/6 main runs",
        ),
        (
            "Measured benefit",
            g["measured_runtime_benefit"],
            "Six pairs, combined penalized mean and both scenario means",
        ),
        (
            "Alternative correctness",
            g["alternative_correctness"],
            "Authored complete inventories; unchanged long-list failures",
        ),
        (
            "Native recovery correctness",
            g["recovery_correctness"],
            "Declared lifecycle transitions, original-source withdrawal/history and surviving dependency paths; delivery is separate",
        ),
        (
            "S delivered lifecycle",
            g["delivered_S_lifecycle"],
            f"{m['S_journeys_correct_complete']}/2 journeys",
        ),
        (
            "Native integrity/regression",
            g["native_integrity_and_regression"],
            "Dependency/replay/restart/PLN and fixed component cohorts",
        ),
        (
            "Independent evidence",
            "BLOCKED_ANNOTATION",
            "Zero reviews; immutable packet/pilot",
        ),
    ]
    (PUBLIC / "cycle-17-package-matrix.md").write_text(
        "# Cycle 17 package matrix\n\n| Package | Gate | Evidence / limit |\n|---|---|---|\n"
        + "\n".join(
            f"| {name} | {('PASS' if result else 'FAIL') if isinstance(result, bool) else result} | {why} |"
            for name, result, why in rows
        )
        + f"\n\nRetained research arm: **{g['retained']}**. Defaults and permanent promotion remain off. See [results](cycle-17-results.md), [numeric gates](cycle-17-gates.json) and [reproduction](cycle-17-reproduction.md).\n"
    )
    print(g["retained"], testline)


if __name__ == "__main__":
    main()
