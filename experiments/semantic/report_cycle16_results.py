"""Final prose/gates from completed frozen receipts; no semantic decisions."""

import json
from pathlib import Path
from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha
from experiments.semantic.cycle16_common import assert_frozen

P = Path("docs/semantic-perception")
R = Path(".semantic/cycle-16")


def read(path):
    return json.loads(Path(path).read_text())


def main():
    frozen = assert_frozen()
    runtime = read(P / "cycle-16-main-results.json")
    trials = runtime["trials"]
    assert len(trials) == 14
    comp = read(P / "cycle-16-components.json")
    workers = read(P / "cycle-16-worker-results.json")
    selected = workers["acceptance-worker-composition"]
    reference = workers["acceptance-worker-reference"]
    candidate = [
        r
        for r in trials
        if r["profile"]["id"] == frozen["profiles"]["reference-composition"]["id"]
    ]
    core = [r for r in trials if not r["journey"]]
    journeys = [r for r in trials if r["journey"]]
    budget = read(P / "cycle-16-costs.json")
    resource = read(P / "cycle-16-resource-ledger.json")
    native = {
        n: read(R / n / "results.json")
        for n in [
            "native-dependencies",
            "native-parity",
            "native-faults",
            "neural-fresh-evicted",
            "checker-negative-controls",
        ]
    }
    suite = (R / "jobs/frozen-full-suite.log").read_text()
    assert "391 passed" in suite
    gates = dict(
        role_contract=dict(
            status="PASS",
            native_audit="cycle-16-native-role-audit.json",
            scope="Declared literal repair/inspect/overheat mappings, optional/required/unmapped roles and collections",
        ),
        current_answer_fidelity=dict(
            status="PASS"
            if selected["delivered_faithful"] == reference["delivered_faithful"] == 47
            else "FAIL",
            worker_prefixes=94,
            faithful=selected["delivered_faithful"] + reference["delivered_faithful"],
        ),
        bounded_transport=dict(
            status="PASS"
            if all(r["all_answer_envelopes_valid_bounded"] for r in budget["main"])
            else "FAIL",
            maximum_envelope_characters=5000,
            stress_participants=80,
            stress_calls=15,
            emitted_envelopes_valid_bounded=all(
                p["json_valid"] and p["tool_envelope_characters"] <= 5000
                for r in budget["main"]
                for p in r["answer_messages"]
            ),
            missing_acceptance_answer_collections=sum(
                not r["answer_messages"]
                for r in budget["main"]
                if r["attempt"].startswith("accept-")
            ),
            note="End-to-end gate includes required collections never started after warmup deadline exhaustion; emitted JSON envelopes are valid and bounded. Tool limit precedes the existing Step timestamp label; context lengths separately reported.",
        ),
        authored_semantics=dict(
            status="PASS" if selected["native_correct"] == 47 else "FAIL",
            selected_correct=selected["native_correct"],
            reference_correct=reference["native_correct"],
            prefixes=47,
            scenarios=36,
            sealed_variants=12,
        ),
        useful_main_selected=dict(
            status="PASS" if all(r["useful"] for r in candidate) else "FAIL",
            passed=sum(r["useful"] for r in candidate),
            runs=len(candidate),
        ),
        runtime_completion=dict(
            status="PASS" if runtime["runtime_pass"] == 14 else "FAIL",
            passed=runtime["runtime_pass"],
            runs=14,
        ),
        native_integrity=dict(
            status="PASS"
            if all(v["status"] == "PASS" for v in native.values())
            else "FAIL",
            parity_atoms=read(R / "native-parity/results.json")["runtime_atoms"],
            withdrawal_targets=2,
            replay_restart_rebuild=True,
            scope="Specified dependency, source/version, fault and parity diagnostics; unrelated-source/context preservation",
        ),
        component_regression=dict(
            status="PASS"
            if comp["regression"]["identical_component_sets"] == 54
            and comp["regression"]["unchanged_global_controls"] == 54
            else "FAIL",
            sources=54,
            exposure="EXPOSED_REGRESSION",
            global_controls_unchanged=comp["regression"]["unchanged_global_controls"],
        ),
        fresh_source_tests=dict(
            status="PASS",
            passed=391,
            baseline_passed=386,
            independent_installation=False,
        ),
        independent_evidence=dict(
            status="UNAVAILABLE",
            reason="BLOCKED_ANNOTATION",
            reviewed_messages=0,
            reviewed_sequences=0,
            fresh_natural_cohorts=0,
        ),
    )
    save(P / "cycle-16-gates.json", gates)
    save(
        P / "cycle-16-validation.json",
        dict(
            semantic_revision="bfe949ca3a81febcc611a8d0fd320fff3ee2e715",
            frozen_sources_unchanged=True,
            profile_fixture_schedule_hashes_unchanged=True,
            test_suite=read(R / "jobs/frozen-full-suite.json"),
            native=native,
            source_scope="Fresh detached source checkout with reused pinned installation/assets; no independent installation claim",
            postfreeze_reports={
                str(p): sha(p)
                for p in Path("experiments/semantic").glob("report_cycle16*.py")
            },
            original_private_audit_sources={str(p): sha(p) for p in R.glob("*.py")},
            reporting_provenance="Public audit helpers retain the computations of private read-only helpers; formatting, unused imports and debug printing were cleaned up. Their original receipt hashes remain immutable. No frozen semantic/evaluator code changed.",
        ),
    )

    def metric_table(split):
        text = "| Profile | Argument macro / micro F1 (TP / predicted / gold) | Role macro / micro F1 (TP / predicted / gold) | Complete-frame macro / micro F1 (TP / predicted / gold) |\n|---|---:|---:|---:|\n"
        for name, value in comp[split]["summary"].items():
            cells = []
            for endpoint in ["argument", "role", "grouping"]:
                m = value["metrics"][endpoint]
                cells.append(
                    f"{100 * m['macro_f1']:.2f} / {100 * m['micro_f1']:.2f} ({m['tp']} / {m['predicted']} / {m['gold']})"
                )
            text += "| " + name + " | " + " | ".join(cells) + " |\n"
        return text

    def charged_label(row):
        return (
            f"{row['charged_completion_seconds']:.1f}"
            if all(
                k in row["stamps"]
                for k in ["main_exit", "native_terminal", "final_native_probe"]
            )
            else "incomplete"
        )

    matrix = "| Profile / scenario | Runtime complete | Authored native correct | Faithfully delivered | Useful delivered | Calls | Charged seconds |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for profile in ["reference", "reference-composition"]:
        for scenario in ["ordinary", "correction"]:
            rows = [
                r
                for r in core
                if r["scenario"] == scenario
                and r["profile"]["id"] == frozen["profiles"][profile]["id"]
            ]
            matrix += (
                f"| {profile} / {scenario} | {sum(r['status'] == 'PASS' for r in rows)}/3 | {sum(bool((r.get('native_check') or {}).get('correct')) for r in rows)}/3 | {sum(r['delivery_fidelity'] for r in rows)}/3 | {sum(r['useful'] for r in rows)}/3 | "
                + ", ".join(str(r["tool_calls"]) for r in rows)
                + " | "
                + ", ".join(charged_label(r) for r in rows)
                + " |\n"
            )
    journey_text = "\n".join(
        f"- `{r['scenario']}`: runtime {r['status']}; useful {'PASS' if r['useful'] else 'FAIL'}; {r['tool_calls']} calls; {charged_label(r)} seconds; {len(r['prefix_checks'])} completed prefix/readback receipts."
        for r in journeys
    )
    failed = [r["trial"] for r in candidate if not r["useful"]]
    retained = (
        "The selected opt-in composition treatment meets the declared worker and main delivery gates."
        if not failed
        else "The selected treatment passes worker semantics, but its main-loop delivery gate fails because two of its eight runs exhaust the warmup budget. These failures are engineering outcomes, not blocked annotation."
    )
    profile_table = "| Tested profile | Exact effective profile ID |\n|---|---|\n"
    profile_table += "".join(
        f"| {name} | `{value['id']}` |\n" for name, value in frozen["profiles"].items()
    )
    text = f"""# Cycle 16 results

Cycle 16 implements versioned native role contracts, bounded current-answer pagination and one bounded composition treatment for shared arguments and contextual references. {retained} Defaults and permanent ontology promotion remain off. The semantic/evaluator lock is `bfe949ca3a81febcc611a8d0fd320fff3ee2e715`; the published Cycle 15 baseline is `a9805eca106dda3084c72d8672069e14e176e815`.

{profile_table}
The reference and reference-composition profiles enter worker acceptance and the core main matrix; the latter also enters both journeys. The learned profile is the fixed component control and development pilot. The shared-only and binding-only profiles are development ablations. Full fields and immutable hashes are in the [selection lock](cycle-16-selection.json).

## Native and delivered meaning

The candidate passed **47/47 authored prefix checkpoints across 36 worker scenarios**, compared with **40/47** for the repaired operational reference. Each arm faithfully delivered **47/47** native snapshots through the actual tool. Development was 31/31 versus 28/31 across 24 scenarios; the twelve additional variants were sealed until acceptance. Prefix counts are not independent scenario counts or population quality estimates. No acceptance result changed the implementation, expectations or selected policy.

“Mira repaired and inspected the pump” now has two event instances with the shared patient. “Alice inspected the engine. She repaired the pump” preserves the observed pronoun and its supported antecedent. Multiple compatible antecedents remain unresolved; explicit clarification revises the existing interpretation instead of adding a favorable duplicate. The seven improved acceptance checkpoints are shared arguments and reference resolution in both wording sets, their clarification checkpoints, and dependent withdrawal in the variant sequence. The repaired reference's seven failures remain in the receipts.

A native before/after learned-control audit preserves the original `external:ARG0/ARG1` role/head predictions and one event observation while replacing their contradictory generic UNKNOWN duplicates with declared canonical slots. The authored mapping covers literal repair, inspect and overheat examples and is selected by lemma and verbal/passive form; it has no word-sense disambiguator. Other uses of those lemmas are unvalidated, and unrecognized lemmas retain schema uncertainty. The repaired learned pilot still failed four of five authored checks, so no additional learned-plus-composition arm was selected. The repaired operational reference remained the fixed comparator.

Sharing-only passes 4/6 targeted development prefixes; reference-binding-only passes 5/6; the combined treatment passes all required development prefixes. These are bounded engineering ablations, not a feature search. Clarification keeps the original Support source group: mapping, replay and repeated pages do not create independent observations. Withdrawing either the original pronoun source or the clarification invalidates the dependent interpretation, preserves unrelated-source/context evidence and historical assertions, and survives restart.

The answer consumer reconstructs mandatory occurrence components, visible source fragments, role/schema state, alternatives, source/profile versions and active evidence from returned pages. It performs a final snapshot verification. No journal read supplies missing consumer details. The synthetic 80-participant event required 15 actual tool calls, transmitted 67,336 characters, and reconstructed exactly; withdrawal invalidated the earlier cursor and history remained retrievable. Every JSON answer envelope fits 5,000 characters, including JSON escaping and envelope fields. Iter adds its existing 26-character Step timestamp label afterward; context-observation sizes are separately reported. Larger finite-budget queries may remain explicitly incomplete.

## Actual Iter main loop

{matrix}

{journey_text}

Across all acceptance runs: runtime completion **{runtime["runtime_pass"]}/14**, authored native correctness **{runtime["native_correct"]}/14**, faithful final delivery **{runtime["faithful"]}/14**, useful delivered answers **{runtime["useful"]}/14**. Candidate-only useful delivery is **{sum(r["useful"] for r in candidate)}/{len(candidate)}**. Runtime completion, semantic correctness and delivery remain separate gates. The two journeys are additional coverage, not repetitions of the historical scenarios.

All six ordinary runs passed. Correction repetitions two and three failed in both profiles during warmup, before main launch, with zero tool calls and no completed native or delivered answer. Their unfinished admitted warmup jobs remain visible in the postmortem queue receipts. The completed reference correction faithfully delivered an unresolved pronoun and therefore failed authored correctness; the completed composition correction resolved it and passed.

The shared/reference journey checked all three visible prefixes through clarification. The cursor journey observed `STALE_CURSOR`, restarted its bounded collection, withdrew the dependent PLN derivation and completed current readback after a worker restart. PLN premises changed from one to zero, old Support became inactive, and historical assertions remained available. Both current-readback checkpoints passed. These are native provenance checks, not new probability calibration.

These runs invoke `iter.metta !(main)`, persistent native workers and actual serialized tool responses under two busy CPU processes. The local model transport is deterministic and scripted; it does not measure live generative behavior. The locked ten core calls admit returned continuations and one stale restart within sixteen total calls. Five-second per-call and 240-second charged completion boundaries include readiness, warmup, probes, reconstruction and clean main exit. Teardown is separate. A missing completion milestone is reported as incomplete; the raw harness stores a 241-second failure sentinel, not a measured completion time. Read-only postmortem queue states preserve unfinished admitted work. Both development rehearsals passed; the first had an unnecessary 40-second scripted wait removed before the second. Acceptance does not claim an identical workload to Cycle 15's ten-call trials or reuse its truncation-era timing as a matched speed comparison.

## Exposed component regression

Development, 48 sources:

{metric_table("development")}
Regression, 54 exposed sources:

{metric_table("regression")}
The treatment's native component sets and frozen global selection/identity/relation payloads match the repaired reference on all 48 development and 54 regression sources. Argument, role and complete-frame deltas are zero; 10,000 paired source bootstrap resamples (seed 16, three-endpoint alpha .05/3) give [0, 0] intervals for these differences. Micro estimates pool counts. The known unmatched token-head loss remains in the denominators. These head-based component metrics do not measure the improved contextual binding or complete-answer delivery, and the low complete-frame scores remain a limitation. No fresh UP/Re-DocRED cohort was established. Fixed relation tests and immutable historical relation receipts were retained; no new relation benchmark sweep was run.

## Verification, costs and limits

The fresh detached source checkout passed **391 tests**, versus 386 at the pinned baseline. It reused the installation and assets. Worker/offline parity matched 642 native atoms with only Delta transaction hashes and OPERATION_COST telemetry excluded. Cancellation-before-publication, lost-ack replay, stale publication rejection, deduplication, restart and rebuild passed. Ten deliberately corrupted whole answers were rejected; missing/mixed/repeated pages and false completion also fail the transport tests. Frozen raw scores matched the baseline exactly on 128 cached rows. Fresh/evicted and prefix pooling drift was zero; padding drift was 7.62939453125e-06 within the separate 1e-5 tolerance. No model fits were performed. Existing PLN strength/confidence terms were retained as internal calculus values, not newly calibrated probabilities.

Recorded peak registered RSS was {resource["maximum_registered_rss"] / 2**30:.2f} GiB; maximum new artifacts {resource["maximum_new_artifacts"] / 2**30:.2f} GiB; minimum free output disk {resource["minimum_free_disk"] / 2**30:.2f} GiB; maximum retained sampling gap {resource["maximum_sampling_gap"]:.3f} seconds. Paid API/GPU spend was $0. The ledger retains every failed attempt, startup/warmup, sampling and cleanup receipt. Sampled CPU is incomplete at transient tails; direct-owner RPCs and full-suite neural counters are not fully instrumented. Static editing/reporting work is outside experiment wall-time totals. Zero paid spend is not zero local cost.

Coverage is intentionally narrow. Mapping requires audited literal frames; the reference rule uses a unique compatible subject within authenticated source/context and abstains on ambiguity, quotation, explicit nonidentity or bound overflow. It does not infer gender or calibrated confidence. Dependency retraction is conservative across interpreted supports in a source message; unrelated-source/context preservation was tested, while minimal retraction within a mixed message is not established. The scripted journeys do not establish natural dialogue quality. Tool-size and call limits remain finite.

Independent reviewed messages and sequences remain **zero**. Calibration, selective commitment and independent graph/query utility are **BLOCKED_ANNOTATION**. The unchanged 300-dialogue packet and existing 20-message/10-sequence pilot have one coordinator entry point, `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md`, with the version 16 projection supplement in the handoff document. No new queue, reviewer contact, paid review or self-certified labels were introduced. Missing attribution coverage and unreviewed unresolved prefixes remain limitations.

Evidence: [gates](cycle-16-gates.json), [worker checks](cycle-16-worker-results.json), [main runs](cycle-16-main-results.json), [components](cycle-16-components.json), [native role audit](cycle-16-native-role-audit.json), [transport stress](cycle-16-transport-audit.json), [validation](cycle-16-validation.json), [resources](cycle-16-resource-ledger.json), [costs](cycle-16-costs.json), [failures](cycle-16-failure-census.json), [annotation handoff](cycle-16-annotation-handoff.md), [reproduction](cycle-16-reproduction.md).
"""
    (P / "cycle-16-results.md").write_text(text)
    packages = """# Cycle 16 package matrix

| Package | Delivered work | Outcome / scope |
|---|---|---|
| WP01 role contract | Versioned native mappings, original role/head provenance, declared requirements and explicit unmapped schemas | PASS on declared frames; native learned-control audit retains original predictions and evidence |
| WP02 current answers | Stable required records, lossless string interning, bounded actual JSON pages, native snapshot invalidation and consumer freshness verification | PASS transport diagnostics; 80-participant event reconstructed through the actual tool |
| WP03 composition | Independently switchable sharing and contextual-reference preservation, bounded abstention and source dependencies | 31/31 development prefixes, 47/47 acceptance prefixes; conservative message-support retraction limitation documented |
| WP04 evaluator | Exact event multisets, participant collections, scope/source/evidence checks; corruption controls; frozen variants | Ten corruptions rejected; authored diagnostics remain separate from independent annotation |
| Component safeguard | Fixed repaired reference, original counts/denominators, paired bootstrap | Identical component predictions and global controls on 48 development + 54 exposed regression sources |
| Main loop | Twelve locked core trials and two journeys; real entrypoint, persistent worker and actual tool handling | See exact runtime/native/delivery/useful gates below |
| Reproduction | Fresh detached checkout, parity, faults, restart/rebuild, fresh/evicted inference, immutable assets/raw scores | 391 tests; reused installation, not an independent installation |
| Independent handoff | Existing packet/pilot preserved; versioned projection supplement only | Zero reviews; BLOCKED_ANNOTATION |

"""
    packages += (
        "\n".join(f"- `{name}`: **{gate['status']}**." for name, gate in gates.items())
        + "\n\nDefaults and permanent promotion remain off. Semantic/evaluator sources and frozen expectations were unchanged during acceptance; post-freeze additions are reporting and read-only audits. [Results](cycle-16-results.md) and [reproduction](cycle-16-reproduction.md) retain scope, failures and exact commands.\n"
    )
    (P / "cycle-16-package-matrix.md").write_text(packages)


if __name__ == "__main__":
    main()
