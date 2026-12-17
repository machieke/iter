"""Render frozen measurements and gate decisions; never execute or retry a trial."""

import json
import re
from collections import Counter
from .cycle18_common import ROOT, PUBLIC, assert_frozen
from .cycle18_report import read, terminal
from .cycle4_corpus import save
from .cycle8_corpus import sha


def delivery_audit(main_results):
    rows = []
    for cell in main_results["cells"]:
        folder = ROOT / cell["name"]
        final = terminal(folder / "responses.jsonl")
        current = {}
        for request in read(folder / "requests.json", []):
            for message in request.get("payload", {}).get("messages", []):
                if message.get("role") != "tool":
                    continue
                raw = str(message.get("content", ""))
                try:
                    value = json.loads(raw[raw.index("{") :])
                except (ValueError, TypeError):
                    continue
                if not isinstance(value, dict) or value.get("status") != "CURRENT":
                    continue
                current[message.get("tool_call_id")] = {
                    k: value.get(k)
                    for k in [
                        "status",
                        "snapshot",
                        "scope",
                        "semantic_complete",
                        "readiness_revision",
                    ]
                }
        answer = (final or {}).get("answer", {})
        rows.append(
            dict(
                name=cell["name"],
                current_verification_observed=bool(current),
                current_receipts=current,
                final_delivered=final is not None,
                final_status=cell["final_status"],
                final_answer_verified_current=answer.get("verified_current"),
                final_answer_semantic_complete=answer.get("semantic_complete"),
                final_answer_historical=answer.get("historical"),
                mandatory_actions_complete=None
                if not cell["receipt_available"]
                else (cell["core_actions"] == 10)
                if cell["scenario"] in {"ordinary", "correction"}
                else (final or {}).get("status") == "CURRENT_COMPLETE",
                mandatory_remaining=(final or {}).get("mandatory_remaining"),
                workflow_remaining=(final or {}).get("workflow_remaining"),
                prefixes_completed=(final or {}).get("prefixes_completed"),
                prefix_checks=cell["prefix_checks"],
                sources={
                    name: sha(folder / name)
                    for name in ["requests.json", "responses.jsonl", "results.json"]
                    if (folder / name).exists()
                },
            )
        )
    save(
        PUBLIC / "cycle-18-main-delivery-audit.json",
        dict(
            cells=rows,
            interpretation="CURRENT receipts are deduplicated actual tool responses retained in request histories. Their presence establishes a verification observation, not indefinite freshness or final completion. Final R18/S18 answer metadata is reported directly; absent metadata in R17 or an incomplete message stays null. Core action completion requires all ten original actions, including final send. Lifecycle completion requires the final CURRENT_COMPLETE outcome, with individual prefix checks retained. This audit does not change frozen success decisions.",
        ),
    )
    return {row["name"]: row for row in rows}


def version_audit(comparisons):
    cohorts = {}
    for name in ["development", "historical_exposed", "new_authored_variants"]:
        rows = []
        for case in comparisons[name]["cases"]:
            for arm in ["S17", "S18"]:
                for inventory in (case.get(arm) or {}).get("inventories", []):
                    expected = inventory["expected_versions"]
                    actual = inventory["actual_versions"]
                    errors = [
                        dict(occurrence=o, expected=expected[o], actual=actual.get(o))
                        for o in inventory["actual_inventory"]
                        if o in expected and actual.get(o) != expected[o]
                    ]
                    if errors or inventory["out_of_set"]:
                        rows.append(
                            dict(
                                case=case["case"],
                                arm=arm,
                                occurrence=inventory["occurrence"],
                                in_set_version_errors=errors,
                                out_of_set=inventory["out_of_set"],
                                strict_expected_version_map_matches=inventory[
                                    "versions_match"
                                ],
                            )
                        )
        cohorts[name] = rows
    save(
        PUBLIC / "cycle-18-version-audit.json",
        dict(
            cohorts=cohorts,
            comparison_sha256=sha(PUBLIC / "cycle-18-candidate-comparisons.json"),
            interpretation="Out-of-set retained candidates are absent from the expected version map and can fail its strict comparison. Only mismatches for the same expected candidate occurrence establish an in-set version error; this is not evidence that every out-of-set candidate has a stale native source version.",
        ),
    )


def main():
    lock = assert_frozen()
    m = read(PUBLIC / "cycle-18-main-results.json")
    delivery = delivery_audit(m)
    p = read(PUBLIC / "cycle-18-runtime-parity.json")
    c = read(PUBLIC / "cycle-18-candidate-comparisons.json")
    version_audit(c)
    components = read(PUBLIC / "cycle-18-components.json")
    validation = read(PUBLIC / "cycle-18-validation.json")
    resources = read(PUBLIC / "cycle-18-resource-ledger.json")
    jobs = {j["name"]: j for j in resources["jobs"]}

    def passed(name):
        return jobs.get(name, {}).get("status") == "COMPLETED"

    def valid(name):
        return validation.get(name, {}).get("status") == "PASS"

    suite_log = ROOT / "jobs/verification-fresh-full-suite.log"
    counts = (
        re.findall(r"(\d+) passed", suite_log.read_text()) if suite_log.exists() else []
    )
    tests = int(counts[-1]) if counts else None
    native_parity = (
        p["comparable"] == 47
        and not p["view_differences"]
        and p["semantic_atoms_equal"] is True
    )
    main_parity = all(
        r["exact_native_delivered_view_equal"] is not False for r in p["main_pairs"]
    )
    component_pass = all(
        components.get(n, {}).get("sources") == count and not components[n]["changes"]
        for n, count in [("development-components", 48), ("acceptance-components", 54)]
    )
    shared_verification = (
        passed("verification-fresh-full-suite")
        and tests is not None
        and component_pass
        and native_parity
        and valid("verification-final-assets")
        and valid("verification-fresh-neural")
    )
    runtime_regression = shared_verification and valid("verification-R18-faults")
    treatment_cells = [r for r in m["cells"] if r["arm"] in {"R18", "S18"}]
    protocol = (
        passed("verification-fresh-full-suite")
        and valid("verification-controls")
        and valid("diagnostic-4-profile-parity")
        and all(
            not r["consumer_errors"]
            and (r["max_helper_seconds"] is None or r["max_helper_seconds"] < 5)
            for r in treatment_cells
        )
    )
    inventory = all(
        c[n]["summaries"]["S18"]["checkpoints"] == total
        and c[n]["summaries"]["S18"]["full_new_contract"] == total
        and c[n]["summaries"]["S18"]["faithful"] == total
        for n, total in [
            ("development", 24),
            ("new_authored_variants", 24),
            ("historical_exposed", 60),
        ]
    )
    recovery = (
        valid("diagnostic-6-inventory-recovery")
        and valid("verification-R18-faults")
        and valid("verification-S18-faults")
        and passed("development-exposed-S18")
        and passed("acceptance-new-S18")
    )
    publication = read(PUBLIC / "cycle-18-publication.json", {})
    published = (
        publication.get("verified") is True
        and len(
            {
                publication.get(k)
                for k in ["local_sha", "remote_git_sha", "github_api_sha"]
            }
        )
        == 1
        and publication.get("local_sha") is not None
    )
    resource_integrity = (
        resources["all_retained_samples_healthy"]
        and resources["maximum_registered_rss"] <= 16 * 1024**3
        and resources["maximum_new_artifacts"] <= 6 * 1024**3
        and resources["minimum_free_disk"] >= 20 * 1024**3
        and resources["maximum_sampling_gap"] <= 5
        and not any(r["remaining"] for r in resources["cleanup"])
        and not any(j["status"] == "RUNNING" for j in jobs.values())
    )
    outcomes = [
        native_parity and main_parity,
        protocol,
        m["successes"]["R18"] == 6,
        m["cost_nonregression"],
        inventory,
        recovery,
        m["successes"]["S18"] == 2,
        shared_verification and valid("verification-S18-faults"),
    ]
    reasons = [
        "Exact R17/R18 legacy views and semantic atoms; comparable completed main views must also agree.",
        "Final suite, corruption controls and profile/error checks; observed treatment helper lifetimes and consumer errors remain explicit.",
        f"R18 completes {m['successes']['R18']}/6 required core runs.",
        f"{m['valid_pairs']}/6 valid pairs; no increase required overall or in either scenario.",
        "Exact inventories and full contracts required at all 24 development, 24 new-variant and 60 historical exposed checkpoints. Partial cohorts cannot pass.",
        "Bounded recovery controls pass only alongside required worker integrity. The combined withdrawal timeout and frozen variant clarification failure remain failures.",
        f"S18 completes {m['successes']['S18']}/2 required lifecycle journeys.",
        "Fresh full suite, 48/54 component controls, model/parser hashes, fresh/evicted inference, native parity and fault/replay checks.",
    ]
    gates = {
        f"G{i}": dict(
            name=lock["gates"][f"G{i}"],
            status="PASS" if outcome else "FAIL",
            reason=reason,
        )
        for i, (outcome, reason) in enumerate(zip(outcomes, reasons), 1)
    }
    gates["G9"] = dict(
        name=lock["gates"]["G9"],
        status="BLOCKED_ANNOTATION",
        reason="Zero independently reviewed messages and zero reviewed sequences; marked mechanical fixtures are not reviews.",
    )
    gates["G10"] = dict(
        name=lock["gates"]["G10"],
        status="PASS"
        if published and resource_integrity
        else "BLOCKED_PUBLICATION"
        if not published
        else "FAIL",
        reason="Frozen hashes, retained attempts, resource/cleanup accounting, artifact manifest and matching local/Git/API publication receipt.",
    )
    totals = Counter(
        "BLOCKED" if g["status"].startswith("BLOCKED") else g["status"]
        for g in gates.values()
    )
    runtime_qualified = (
        all(gates[f"G{i}"]["status"] == "PASS" for i in [1, 2, 3, 4, 10])
        and runtime_regression
    )
    semantic_qualified = lock["S18_development_eligible"] and all(
        gates[f"G{i}"]["status"] == "PASS" for i in [1, 2, 5, 6, 7, 8, 10]
    )
    save(
        PUBLIC / "cycle-18-gates.json",
        dict(
            gates=gates,
            counts=dict(totals),
            R18_qualified=runtime_qualified,
            S18_qualified=semantic_qualified,
            R18_relevant_regression=runtime_regression,
            retained_runtime="R18-v2" if runtime_qualified else "R17/R2",
            retained_semantics="selected v16 reference-composition",
            S17_promoted=False,
            defaults_enabled=False,
            permanent_promotion=False,
            full_suite_passed=passed("verification-fresh-full-suite"),
            full_suite_tests_passed=tests,
        ),
    )

    def number(value):
        return "unavailable" if value is None else f"{value:.3f}"

    means = m["mean_penalized_seconds"]
    lines = [
        "# Cycle 18 results",
        "",
        f"The frozen experiment completes **{m['successes']['R18']}/6 R18 core runs** and **{m['successes']['S18']}/2 S18 lifecycle journeys**. Gates: **{totals['PASS']} pass, {totals['FAIL']} fail, {totals['BLOCKED']} blocked**. R18 is {'qualified' if runtime_qualified else 'not qualified'} under the conjunctive runtime rule. The retained runtime is {'R18-v2' if runtime_qualified else 'R17/R2'}. S18 remains ineligible; the selected v16 reference-composition semantics remain the baseline. S17 is not promoted. Defaults and permanent identity promotion remain off.",
        "",
        "Freeze: `c168f167c8e229e222ea2f87c477fd0002346336`. R17 is the exact nominated R2 runtime `7a644b41992754ddc765b4db7782cd72fb43cf43` with the original frozen consumer/harness. R18 production variant 2 is pinned separately at `ed1c46c3548ff64415d3875f3815d503f4a4cb5b`; it preserves the v16 semantic profile. S17 control and S18 use the common new production consumer. No encoder/parser/model, fitting, role-vocabulary or global-selection changes were made.",
        "",
        "## Actual-main delivery and cost",
        "",
        f"All fourteen cells retain their frozen schedule and original inputs, warmup, running-status replacement, scopes and obligations. Core/journey caps are 16/24 calls, five seconds per helper, 240 charged seconds and 5,000 characters per semantic answer envelope. Valid failed attempts cost 240 seconds; invalid or unexecuted comparisons remain unavailable. There are {m['valid_pairs']}/6 valid core pairs. Overall mean penalized cost is **{number(means['R17'])} seconds for R17** and **{number(means['R18'])} seconds for R18**. Successful-pair timing ratios and raw paired costs are reported separately in [main results](cycle-18-main-results.json). These are controlled finite trials, not population speed or reliability estimates.",
        "",
        "| Cell | Native correct | Delivered correct / faithful | CURRENT receipt observed | Core actions / calls | Final status | Charged / penalized seconds | Valid |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cell in m["cells"]:
        actions = cell["core_actions"] if cell["arm"] != "S18" else "n/a"
        lines.append(
            f"| {cell['name']} | {cell['native_correct']} | {cell['delivered_correct']} / {cell['fidelity']} | {delivery[cell['name']]['current_verification_observed']} | {actions} / {cell['tool_calls']} | {cell['final_status']} | {number(cell['charged_seconds'])} / {number(cell['penalized_seconds'])} | {cell['valid']} |"
        )
    concurrent = delivery["acceptance-S18-journey-concurrent"]
    decisions = read(
        ROOT / "acceptance-S18-journey-concurrent/budget-decisions.json", []
    )
    if concurrent["final_status"] == "INCOMPLETE" and decisions:
        last = decisions[-1]
        lines += [
            "",
            f"The concurrent acceptance journey ended with {concurrent['prefixes_completed']} completed prefixes. Its last reservation had {last['calls_left']} calls left but required {last['minimum_remaining']}: {last['remaining_pages']} pages, {last['verification']} verification and {last['mandatory_left']} mandatory final action. It sent a truthful INCOMPLETE instead of claiming the correct native terminal state had been delivered.",
        ]
    lines += [
        "",
        "`None`/unavailable means no corresponding observation; a missing check is not a measured incorrect graph. A clean process exit, correct native graph, faithful reconstruction and complete required delivery are separate outcomes. Honest `INCOMPLETE` fails the delivery target. Full reconstructed documents may be assembled for final send; each semantic transport response retains the original envelope cap.",
        "",
        "The [delivery audit](cycle-18-main-delivery-audit.json) separates observed CURRENT receipts, final-answer freshness metadata, mandatory-action completion and prefix checks. A CURRENT observation at an earlier prefix does not establish final freshness; absent metadata remains null.",
        "",
        "| Scenario | R17 penalized mean | R18 penalized mean |",
        "|---|---:|---:|",
    ]
    for scenario, values in m["scenario_means"].items():
        lines.append(
            f"| {scenario} | {number(values['R17'])} | {number(values['R18'])} |"
        )
    increased = [
        name
        for name, values in m["scenario_means"].items()
        if values["R17"] is not None
        and values["R18"] is not None
        and values["R18"] > values["R17"]
    ]
    if increased:
        lines += [
            "",
            f"G4 fails because the R18 penalized mean increases in {', '.join(increased)}. Better overall penalized cost or complete core delivery cannot override this frozen scenario requirement; R17/R2 remains the runtime comparator.",
        ]
    lines += [
        "",
        "## Candidate inventories and native revision",
        "",
        "Counts below aggregate errors across checkpoints; repeated candidates across prefixes count repeatedly. S17's absent new metadata is reported separately from actual inventory errors. An out-of-set candidate can also fail the expected version map; that alone does not establish a stale native source version. Expected spans and ordering were locked independently of the parser/resolver.",
        "",
        "| Cohort / arm | Recorded / required prefixes | Exact inventories / observed inventories | Missing / extra candidates | Event-correct prefixes | Faithful prefixes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cohort in ["development", "historical_exposed", "new_authored_variants"]:
        comparison = c[cohort]
        for arm, row in comparison["summaries"].items():
            lines.append(
                f"| {cohort} / {arm} | {row['checkpoints']} / {comparison['expected_prefixes']} | {row['exact_inventory']} / {row['inventory_checkpoints']} | {row['missing_candidates']} / {row['out_of_set_candidates']} | {row['event_correct']} | {row['faithful']} |"
            )
    lines += [
        "",
        "The final admission revision repairs the controlled development inventories and the historical exposed long-name cases while preserving final-sixteen ordering, truthful overflow and unresolved ambiguity. All 47 S18 legacy checkpoints passed. The 48-source development and 54-source exposed component comparisons retain all changed-output records in [component results](cycle-18-components.json); no cases are excluded after results.",
        "",
        "**The new S18 variant cohort failed at its sixth checkpoint.** Five checkpoints completed; the clarification checkpoint failed, and eighteen later checkpoints were not executed. Lena was already present in the complete sixteen-candidate inventory, but its durable native identity was `OCCURRENCE_LOCAL_ONLY`. The unchanged revision path requires exactly one `ROLE_HEAD_ONLY` Reference and raised `REVISION_REFERENCE: ambiguous antecedent native identity`. This is an admission-to-native-projection failure, not a missing-candidate observation at the preceding checkpoint. The [journal-backed audit](cycle-18-variant-failure-audit.json) preserves the evidence. No repair or retry replaces the frozen failure, and observed exact subsets cannot establish a full variant pass.",
        "",
        "The initial combined historical S18 run also failed on an original-source withdrawal RPC after 37 correct, faithfully delivered checkpoints. Its first thirty checkpoints form the original development cohort. A separate original thirty-prefix variant cohort completed, repeating seven already observed prefixes and supplying twenty-three remaining ones. These are sixty distinct checkpoints, not sixty-seven, and the combined-run failure remains retained. See [paired inventories](cycle-18-candidate-comparisons.json), [all worker attempts](cycle-18-worker-results.json), and [cohort accounting](cycle-18-exposed-cohort-plan.json).",
        "",
        "## Retained development and integrity evidence",
        "",
        "The first runtime rehearsal reconstructed the correct correction answer but exceeded 240 charged seconds before completing all obligations. The second and final rehearsal observed in-flight correction, rejected the stale cursor and delivered two required prefixes, then sent `INCOMPLETE`: after twenty calls, three pages, verification and final send required five calls while only four remained. It stopped after 21 calls and 116.676 charged seconds; its maximum helper lifetime was 3.699 seconds. Both failed rehearsals remain in [rehearsal receipts](cycle-18-rehearsals.json). There were two cumulative runtime variants, two main rehearsals and six targeted diagnostic executions.",
        "",
        "Initial admission revision 1 passed 20/24 development checkpoints. The stage audit found a narrowly embedded list `appos` edge; revision 2 repaired those four checkpoints without changing expected spans or sets. Diagnostic 3 failed because its direct native fixture omitted withdrawal handling; the original failure remains, and diagnostic 6 completed the corrected six-checkpoint procedure. Final checker corruption controls also re-score those saved native views without new inference or another native diagnostic.",
        "",
        "Readiness is shared between the bounded wait and returned status. The development helper diagnostic measured a near-boundary transition, failures, version mismatch and omitted status records, with a 2.863-second maximum helper lifetime. Its prototype profile differs from final S18; its recorded readiness/runtime source bytes match the final affected implementation. Final profile/error handling, current receipt validation and serialized transport are separately covered by the final suite and profile/parity checks. Pre-freeze diagnostics remain development evidence, with original source snapshots and dirty-worktree status retained; they are not relabeled fresh frozen trials.",
        "",
        f"The fresh detached full suite {'passed' if passed('verification-fresh-full-suite') else 'did not pass'} with **{tests if tests is not None else 'unavailable'} passing tests**. R17/R18 legacy native views match at {p['comparable']}/47 checkpoints; full semantic atom equality is `{p['semantic_atoms_equal']}`. Only Delta transaction hashes and OPERATION_COST timing are excluded. [Validation](cycle-18-validation.json) records profile dispatch, source/Support preservation, alternative justifications, original withdrawal, inventory invalidation, lost acknowledgement, restart/rebuild, model/parser hashes, unchanged raw-score controls and fresh/evicted inference. Raw-score tolerance remains `1e-10`, with separate `1e-5` padding tolerance. Passing controls do not erase the two retained native worker failures.",
        "",
        "## Independent evidence, resources and limits",
        "",
        "Actual independently reviewed messages: **0**. Reviewed sequences: **0**. Existing pilot/import mechanics were checked with marked fixtures; no new packet, queue, coordinator bundle, reviewer contact or purchased review was created. The existing pilot has twenty standalone messages plus ten sequences. Independent contextual quality, calibration, selective commitment and graph/query utility remain `BLOCKED_ANNOTATION`. See the [review blocker](cycle-18-annotation-blocker.json) and locked import protocol.",
        "",
        f"Paid API/GPU spend is **$0** and fits are **0**. Sampled local CPU accounting is {resources['sampled_cpu_seconds']:.2f} seconds, and summed supervised job wall time is {resources['supervised_wall_seconds_sum']:.2f} seconds; these are not interchangeable with elapsed time. Maximum sampled registered RSS was {resources['maximum_registered_rss'] / 1024**3:.3f} GiB; maximum sampled new artifacts {resources['maximum_new_artifacts'] / 1024**3:.3f} GiB; minimum free disk {resources['minimum_free_disk'] / 1024**3:.3f} GiB; maximum retained sampling gap {resources['maximum_sampling_gap']:.3f} seconds. CPU tails, editing, orchestration and reporting are incompletely measured. Nested RPC/evaluation/helper/wait durations must not be added to charged completion time. Missing counters remain unknown. [Resource ledger](cycle-18-resource-ledger.json) and [operation costs](cycle-18-operation-costs.json) retain commands, builds, waits, pages, reservations, forwards, retries and cleanup.",
        "",
        "The absolute inference window remains 2026-12-17 11:16:03.977672–15:16:03.977672 UTC, with a twenty-minute reserve; the numerical window ends at 19:16:03.977672 UTC and does not extend inference admission. Evidence is local at `/data/iter-cycle18-20261217`. Models, licensed/private inputs, vectors, reviewer details and journals remain outside Git; public artifacts contain permitted authored fixtures, numeric evidence and hashes.",
        "",
        "This is deterministic local transport through real `iter.metta !(main)`, not a test of autonomous LLM planning or population language quality. Authored variants and exposed benchmarks are engineering evidence. The fresh checkout reuses pinned installed assets and is not an independent installation. OS caches and external host load are uncontrolled. R18 may qualify independently of S18; no failed S18 outcome promotes S17. See the [package matrix](cycle-18-package-matrix.md), [reproduction guide](cycle-18-reproduction.md), [frozen selection](cycle-18-selection.json), and [artifact manifest](cycle-18-artifacts.json).",
        "",
    ]
    (PUBLIC / "cycle-18-results.md").write_text("\n".join(lines))
    matrix = [
        "# Cycle 18 package matrix",
        "",
        "Engineering delivery and research qualification are separate. A completed bounded evaluation can contain failed attempts and unavailable later checkpoints. Frozen failures are retained; no acceptance trial is retried.",
        "",
        "| Package | Engineering outcome | Evidence |",
        "|---|---|---|",
        "| WP01 shared readiness and completion | Implemented and exercised through real Iter tools; final qualification follows G1–G4 | Runtime build, readiness accounting, main results |",
        "| WP02 admission and invalidation | Versioned narrow repair implemented; candidate/revision boundary failure retained | Stage audit, candidate comparisons, variant failure audit |",
        "| WP03 finite semantic evaluation | Fixed development/exposed/component controls and variant attempts recorded; aborted suffix unavailable | Worker results, cohort plan, execution reuse |",
        "| WP04 existing independent-review pilot | Mechanical import path verified; zero genuine reviews | Import protocol and annotation blocker |",
        "| Actual-main acceptance | All planned cells retained with attempt validity and separate delivery outcomes | Main results and costs |",
        f"| Fresh verification | Full suite passing tests: {tests}; outcomes remain explicit | Validation and resource ledger |",
        f"| Publication | {gates['G10']['status']} | Publication receipt, manifest and reproduction guide |",
        "",
        "| Gate | Outcome | Assessment |",
        "|---|---|---|",
    ]
    matrix += [
        f"| {key} — {g['name']} | {g['status']} | {g['reason']} |"
        for key, g in gates.items()
    ]
    matrix += [
        "",
        f"Counts: {totals['PASS']} passing, {totals['FAIL']} failed, {totals['BLOCKED']} blocked gates. R18 qualification: `{runtime_qualified}`. S18 qualification: `{semantic_qualified}`. Retained semantics: selected v16 reference-composition. Defaults and permanent promotion remain off.",
        "",
        "The combined exposed withdrawal timeout and frozen S18 clarification failure remain native worker failures even though narrower recovery controls pass. The latter preserves five completed prefixes, one failed checkpoint and eighteen unexecuted checkpoints. Honest INCOMPLETE messages remain delivery failures. Missing new S18 metadata in S17 is distinct from incorrect candidate sets or source versions. A fresh checkout with shared installed assets is not an independent installation.",
        "",
        "Detailed outcomes: [results](cycle-18-results.md), [gates](cycle-18-gates.json), [worker comparisons](cycle-18-candidate-comparisons.json), [main receipts](cycle-18-main-results.json), [validation](cycle-18-validation.json), and [reproduction](cycle-18-reproduction.md).",
        "",
    ]
    (PUBLIC / "cycle-18-package-matrix.md").write_text("\n".join(matrix))
    print(
        dict(
            gates=dict(totals),
            R18_qualified=runtime_qualified,
            S18_qualified=semantic_qualified,
            tests=tests,
        )
    )


if __name__ == "__main__":
    main()
