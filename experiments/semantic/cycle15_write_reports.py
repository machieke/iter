"""Render final Cycle15 reports from retained measurements."""

import json
import hashlib
from pathlib import Path

R = Path(".semantic/cycle-15")
P = Path("docs/semantic-perception")


def load(p):
    return json.loads(Path(p).read_text())


def private(name):
    return load(R / name)


def public(name):
    return load(P / f"cycle-15-{name}.json")


def write(name, value):
    value = dict(value, data_notice="cycle-15-data-notice.md")
    (P / f"cycle-15-{name}.json").write_text(json.dumps(value, indent=2) + "\n")


def sha(p):
    value = hashlib.sha256()
    with Path(p).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def pct(x):
    return f"{100 * x:.2f}"


def sec(x):
    return "—" if x is None else f"{x:.2f}"


def table(summary, names):
    text = "| Profile | Attachment macro / micro F1 | Role macro / micro F1 | Grouping macro / micro F1 |\n|---|---:|---:|---:|\n"
    for name in names:
        m = summary[name]["metrics"]
        text += (
            "| "
            + name
            + " | "
            + " | ".join(
                pct(m[k]["macro_f1"]) + " / " + pct(m[k]["micro_f1"])
                for k in ["argument", "role", "grouping"]
            )
            + " |\n"
        )
    return text


def main():
    run = private("runtime/attempts.json")
    assert run["remaining"] == 0
    selection = public("selection")
    dev = public("role-comparisons")
    reg = public("role-regression")
    resource = public("resource-ledger")
    failures = public("failure-census")
    mech = public("mechanisms-development")
    final_mech = public("mechanisms-regression")
    structured = private("structured-selected-recovery/results.json")
    native = private("frozen-parity/results.json")
    neural = private("frozen-neural/results.json")
    numerical = private("frozen-numerical/results.json")
    selected_refit = private("retained-profile-numerical/results.json")
    faults = private("frozen-faults/results.json")
    correction = private("corrected-provenance-verification.json")
    planned = run["manifest"]["planned_trials"]
    passed = sum(t["result"]["status"] == "PASS" for t in run["attempts"])
    correct = sum(
        t["result"].get("structured_answer_check", {}).get("correct", False)
        for t in run["attempts"]
    )
    delivered = sum(
        t["result"].get("first_delivered_correct_seconds") is not None
        for t in run["attempts"]
    )
    times = [
        t["result"]["native_complete_seconds"]
        for t in run["attempts"]
        if t["result"].get("native_complete_seconds") is not None
    ]
    calls = [x for t in run["attempts"] for x in t["result"].get("tool_seconds", [])]
    suite = private("jobs/published-compatibility-suite.json")
    assert suite["status"] == "COMPLETED"
    suite_log = (R / "jobs/published-compatibility-suite.log").read_text()
    assert "386 passed" in suite_log
    gates = {
        "readback_fidelity": dict(
            status="PASS_NATIVE_STRUCTURE",
            development_exact=48,
            regression_structured_exact=54,
            component_projection_exact_sources=101,
            component_projection_sources=102,
            projection_losses=1,
            note="All native structures/annotated rolesets and literal UNKNOWN scope retained. One gold head does not map to a parser token; its attachment/role and affected frame remain misses in component denominators.",
        ),
        "argument_ledger": dict(
            status="PASS",
            development_triples=234,
            regression_triples=275,
            composition_cap_causal_losses=0,
        ),
        "admission_improvement": dict(
            status="UNAVAILABLE_FRESH_COHORT",
            development_macro_gain=mech["admission_statistics"]["macro"]["difference"],
            development_adjusted_interval=mech["admission_statistics"]["macro"][
                "difference_interval"
            ],
            regression=final_mech["admission_statistics"],
            reason="No untouched source population; exposed estimates are exploratory/regression.",
        ),
        "complete_frame_quality": dict(
            status="UNAVAILABLE_FRESH_COHORT",
            development_new_treatments="No candidate beat the strongest frozen control",
            selected_equals_comparator=True,
            semantic_gain_established=False,
        ),
        "width_assignment_comparability": dict(
            status="PASS_MATCHED_COMPARISON",
            training_rows=19591,
            training_source_groups=253,
            matched_assignment_frames=182,
            changed_assignments=13,
            small_exact_cases=44,
            maximum_beam_gap=0,
            claim="Negative/limited development evidence; no complete-frame improvement from joint assignment.",
        ),
        "relations": dict(
            status="PASS_DIAGNOSTIC",
            matched_budget=256,
            integrated_cache_reconciled_records=72,
            maximum_score_drift=1.5543122344752192e-15,
            fresh_confirmation="UNAVAILABLE_FRESH_COHORT",
            support_calibration="BLOCKED_ANNOTATION",
        ),
        "structured_native_answers": dict(
            status="FAIL",
            selected_frozen_receipt_passes=sum(
                r["passed"] for r in structured["records"]
            ),
            cases=len(structured["records"]),
            correction_provenance_audit="PASS after explicit checker-only amendment",
            native_correct_main_runs=correct,
            complete_delivered_main_runs=delivered,
            reason="Generic UNKNOWN roles coexist with external labels; shared/coordinated arguments and pronoun resolution remain incomplete. Main output truncation prevents complete JSON delivery.",
        ),
        "runtime_completion": dict(
            status="PASS"
            if passed == planned
            and len(calls) == planned * 10
            and max(calls) < 5
            and max(times) <= 240
            else "FAIL",
            planned=planned,
            passed=passed,
            tool_calls=len(calls),
            maximum_tool_seconds=max(calls),
            maximum_charged_batch_seconds=max(times),
            boundary_seconds=240,
        ),
        "native_integrity_parity": dict(
            status="PASS",
            worker_offline_atoms=649,
            development_global_identity_equal=48,
            regression_global_identity_equal=54,
            commit_faults=faults,
            neural_fresh_evicted_max_abs=neural["fresh_evicted_max_abs"],
            padding_max_abs=neural["padding_max_abs"],
        ),
        "independent_semantic_quality": dict(
            status="BLOCKED_ANNOTATION",
            reviewed_messages=0,
            reviewed_sequences=0,
            graph_query_utility="Not measured",
            selective_commitment_calibration="Not measured",
        ),
        "annotation_handoff": dict(
            status="PASS_HANDOFF_ONLY",
            messages=20,
            sequences=10,
            reviewed=0,
            private_bundle=str(R / "annotation-pilot-coordinator-v2.zip"),
        ),
    }
    write("gates", gates)
    validation = dict(
        baseline_revision="1e31771663d97d7bea89ddf5238a141cf2b51b28",
        baseline_tests=380,
        frozen_revision="abd09fd9e18a0af94b09058de379733dfb3cbaf8",
        frozen_tests=386,
        compatibility_revision="7263b44e0107a082ea412e455545ae56c0e95e2a",
        compatibility_tests=386,
        compatibility_suite=suite,
        source_checkout_scope="Detached clean source checkouts with reused pinned environment/assets, not an independent installation",
        selected_profile=selection["profile_id"],
        native_parity=native,
        neural=neural,
        numerical=numerical,
        retained_profile_refit=selected_refit,
        commit_faults=faults,
        monitor_fault=private("monitor-fault/results.json"),
        correction_audit=correction,
        publication_receipt=str(R / "publication.json"),
        publication="Git and API comparison recorded after final commit; no self-referential commit hash embedded here",
    )
    write("validation", validation)
    named = [
        "reference",
        "context-10-0/independent",
        "admission-only",
        "compressed-1-0/independent",
        "full-100-0/independent",
        "compressed-1-0/joint",
        "full-100-0/joint",
    ]
    runtime_table = "| Trial | Completion | Charged native completion (s) | Native correct | Delivered correct |\n|---|---|---:|---|---|\n"
    for t in run["attempts"]:
        r = t["result"]
        runtime_table += f"| {t['cell']} | {r['status']} | {sec(r.get('native_complete_seconds'))} | {r.get('structured_answer_check', {}).get('correct', False)} | {r.get('first_delivered_correct_seconds') is not None} |\n"
    unexpected = [j for j in failures["jobs"] if not j["expected_fault"]]
    results = f"""# Cycle 15 results — candidates are not complete propositions

Cycle 15 implements broader bounded role admission, matched compressed/full-width readouts, genuine head/role alternatives, lossless native answers and a usable independent-review handoff. The measured new treatments did **not** improve complete frames over the frozen learned control. The development-selected profile is **`{selection["selected"]}`**, `{selection["profile_id"]}`. It remains opt-in; production defaults and permanent ontology promotion are off. No ontology, encoder, alignment or optimizer sweep was added.

The semantic/source lock is `abd09fd9e18a0af94b09058de379733dfb3cbaf8`, selected from implementation `f988b69aa8aa3e01ff3149de64d38bad0899c823`. Baseline is published Cycle 14 `1e31771663d97d7bea89ddf5238a141cf2b51b28`. A separately verified fixture-only provenance correction is recorded at `7263b44e0107a082ea412e455545ae56c0e95e2a`; frozen receipts and source hashes remain unchanged. Actual-main trials ran the immutable frozen checkout.

## Population and faithful readback

The exposure audit found no untouched UP or Re-DocRED test source groups. Fresh confirmation is `UNAVAILABLE_FRESH_COHORT`, against the locked target 96/minimum 30. Training remains legitimate reuse: 256 UP sources, of which 253 supply the matched 19,591 training rows; development has 48 sources. The previously exposed 54 Cycle 14 UP final sources and 36 Re-DocRED sources are explicitly regression. There are zero independently reviewed contextual labels.

The reader preserves event identity, every role participant/occurrence/component, roleset metadata where annotated, scope, active evidence, resolution and separate historical alternatives. Reopening frozen controls changes no native atoms. Gold native structure and required field recovery is exact on all 48 development and 54 regression examples: 270 events and 509 role triples. The UP token-head projection is exact on 101/102 sources. One regression head `[10,14]` does not match a parser token; the full native span survives, but one attachment/role and its affected grouping remain misses. Unannotated full argument spans and scope are explicit, not inferred gold. Gold serialization tests representation, not extraction quality.

## Admission, width and joint decisions

All percentages below are F1. Development uses the corrected reader throughout:

{table(dev["summary"], named)}

On identical automatic trigger populations and cap 32, broad registered-head admission raises usable attachment recall from 60.82% to 77.35% macro (+16.53 points; adjusted 99% paired-source interval +9.10 to +25.21). Micro recall is 140/234 → 185/234 (59.83% → 79.06%). This is useful development evidence, not a fresh gate pass. With frozen weights, correct active attachments rise 122 → 158, but predicted attachments rise 187 → 346; role and complete-frame F1 fall. Retaining occurrences is not enough to assign their event roles correctly.

The frozen learned-control development ledger covers 211 unique heads, 234 attachments and 234 role triples. First failures: trigger 49, kind eligibility 45, attachment 18, role label 34, complete grouping 66; 22 pass all stages. Regression covers 238 heads and 275 attachments/triples: trigger 65, registration/head mapping 1, kind 51, attachment 23, label 37, grouping 71; 27 pass. Overlapping reasons and strata remain in the per-source ledgers. The sixteen-head composer bound is per current trigger/view and is nonbinding on the eight-head learned path. An active output bound alone is not claimed as a causal loss; historical bound activation timing was not instrumented.

Compressed 188D and full 4156D fits use identical rows, labels, source hashes and 1024D token states, with training-only normalization, seed 0 and regularization 1/10/100. Weight counts are 6,048 versus 133,024, excluding normalization vectors. Feature construction takes 3.60 seconds and all six fits about 60 supervised seconds, with zero new encoder forwards. The full-width model has both more information and more parameters. Best conditional gold-trigger role F1 is 45.94% compressed versus 43.80% full. Automatic native grouping is somewhat higher for full-100 than compressed-1, but both are below the frozen control. No width-driven contextual-quality gain is established. Injection retaining false candidates, gold-only candidates and label replacement are reported separately; the label oracle retains unmatched predictions and may expose multiple gold labels on a matched head.

Joint/independent comparisons match all candidates, scores, top-two labels, unattached/unresolved and coexisting-label options, and eight final heads. Across 182 frames, joint choice changes 13 assignments (4 compressed, 9 full), but grouping F1 is unchanged. Actual nonneutral factor evaluations are 968 and 991; expansions are 62,737 and 55,041. There are 44 small exact cases; forcing the same beam gives zero objective gap on those cases only. The remaining 138 frames use beam eight; their optimality gap is unknown. All admitted heads (up to 32) reach assignment before final truncation. No blanket one-per-role or shared-argument ban is imposed.

## Frozen regression and relationships

{table(reg["summary"], ["reference", "context-10-0/independent", "selected-rerun"])}

The selected rerun reproduces the frozen learned comparator; this is not a semantic gain. The operational reference has higher grouping on regression, but final results do not alter selection. Global selection IDs/scores and full native identity-binding records match the frozen controls on all 48 development and 54 regression sources.

Both frozen relation scorers use the same global256 pair plan, positive-score acceptance and total 256 triple budget. Regression top-one macro F1 is 5.81% reference versus 5.86% evidence; top-two is 5.42% versus 5.41%. Adjusted intervals include zero. Conditional top-one accuracy, top-two hit rate and emitted hit/F1 are separate; top-two may exhaust slots on earlier pairs. Unmatched endpoints, reversals, wrong predicates, abstentions and annotation-relative oracles remain counted. Positive-only labels do not establish unsupported pairs or calibrate NONE/support.

The previous cached/native discrepancy is reconciled on 72 saved integrated records. Cached endpoint rows omit dependency flags used by integrated execution; columns 390,391,396,397 change. Matching those flags and the native exact single-component endpoint projection reproduces pair sets, labels, counts and raw scores (maximum difference 1.55e-15). This explains the discrepancy without changing either frozen model or rewriting earlier scores.

## Structured answers and actual main execution

The structured-answer gate **fails**. The reference passes 11/12 authored worker/query cases, failing shared-argument extraction. The selected learned profile fails the eleven answer cases because generic UNKNOWN slots coexist with external roles, with additional coordinated/shared-argument losses. Explicit clarification does not remove these unresolved slots. The frozen receipt also reports a correction-check failure: it compared Evidence IDs with PLN source-group stamps. A separate native Support join proves affected evidence/derivations are withdrawn, history retained and unrelated evidence unchanged. The checker-only amendment and original receipt are both published; it does not rescue the overall answer gate. Authored cases are not independent semantic gold.

Actual entrypoint is `iter.metta !(main)` with deterministic local transport, two controlled CPU-load processes and ten planned calls. It does not measure live generative quality. Reference and selected profiles differ, so all twelve trials are required. {passed}/{planned} complete the runtime gate, {len(calls)} tool calls are recorded, maximum call {max(calls):.3f}s and maximum charged completion {max(times):.2f}s against five/240 seconds. Startup and warmup stay inside the boundary; cleanup wall time is separately retained.

{runtime_table}

Native correctness and delivery differ. {correct}/{planned} final native states match the authored complete expectation; {delivered}/{planned} deliver a complete matching structured answer through actual tool responses. The unchanged `MAX_TOOL_OUTPUT_CHARS=5000` truncates structured JSON, explaining missing delivery even where native state is correct. The historical predicate-name/substring metrics are retained under legacy names and cannot substitute for complete delivery. No output limit was enlarged after failure. Availability timestamps are first observed matches at ten bounded checkpoints, not a claim about the unobserved earliest instant.

Warm correction retains the original long warmup input and in-flight cancellation. Per-trial readiness, registration, preparation, RPC, queue progress, main launch/exit, native availability and actual delivery are in the timing artifacts. RPC/preparation/progress durations overlap and must not be added. In the first reference repeat, warmup is 58.06s, with 9,087 native RPCs totaling 52.25s and one encoder forward; main launches at 70.73s and completes at 131.50s. This diagnoses the charged pre-ingress work without attributing the entire historical 177.6s delay to neural encoding or retroactively passing Cycle 14's failed trial.

## Verification, failures, cost and independent review

Published baseline: 380 tests. Frozen and post-correction detached checkouts: 386 tests each, reusing pinned assets/environment. Worker/offline parity compares 649 native atoms under only transaction-hash/operational-timing exclusions. Fresh/evicted inference drift is zero; padding drift 7.63e-6 meets its separate 1e-5 tolerance. Matched-width refits have zero drift; the retained Cycle 14 model refit has maximum parameter drift 3.10e-13 and raw-score drift 1.62e-14, within 1e-10. Cancellation, stale versions, lost durable-publication acknowledgement/replay, exact restart/rebuild and escaped-child cleanup after monitoring loss pass.

All failed/interrupted attempts remain in the census ({len(unexpected)} failed/interrupted supervisor jobs outside the planned fault, plus the intentional monitor-loss target). They include the missing pilot output directory, relation tuple normalization, seven overlong hypothesis publications in each of two early attempts, transient vector-rename monitoring failure, deliberate recovery termination, relative fixture path and journal-owner contention. Schema 3 publishes complete per-frame hypotheses in lossless 32,000-character chunks under unchanged native limits; the primary development comparison is rerun in full. No failed cell is silently omitted from the attempt history. Semantic failures remain separate from process success.

Absolute windows begin 2026-12-15 08:09:32.935 UTC: neural deadline 12:09:32.935, numerical 16:09:32.935; neither resets. Limits are 16 GiB RSS, 6 GiB new artifacts, minimum 20 GiB free disk, five-second maximum sampling gap and two inference threads. Peak registered RSS {resource["maximum_registered_rss"] / 2**30:.3f} GiB, maximum sampled new artifacts {resource["maximum_new_artifacts"] / 2**30:.3f} GiB, minimum free disk {resource["minimum_free_disk"] / 2**30:.3f} GiB and maximum retained gap {resource["maximum_sampling_gap"]:.3f}s. Sampled CPU is approximate and includes controlled load; missing final tails, early CPU samples and unsupervised lightweight report bookkeeping are explicit. Interrupted neural tails are lower bounds, never zero-filled. Per-operation native timings, forwards/tokens, fit costs and solver expansion counts are retained; isolated offline pooling/readout/assignment wall-time counters were not retained, so end-to-end arm times are not presented as isolated inference benchmarks. Paid API/GPU spend is $0, not zero local cost.

The immutable 300-dialogue MultiWOZ packet is unchanged. A private blinded pilot supplies 20 messages, 10 sequences, prefix-specific text/forms, instructions, provenance/license and adjudication templates. Attribution cues are absent in the tentative pilot coverage audit; unsupported/genuinely unresolved coverage requires human review. Coverage tags are sampling aids, not gold. No reviewers were contacted and reviewed counts remain zero. Calibration, selective commitment, independent graph/query quality and real task utility remain `BLOCKED_ANNOTATION`. The next human action is assignment of blinded prefixes and return of completed immutable forms; no final labels were used for selection.

Evidence: [gates](cycle-15-gates.json), [role comparisons](cycle-15-role-comparisons.json), [regression](cycle-15-role-regression.json), [mechanisms](cycle-15-mechanisms-development.json), [relations](cycle-15-relation-comparisons.json), [runtime attempts](cycle-15-runtime-attempts.json), [timing breakdown](cycle-15-runtime-breakdown.json), [delivery](cycle-15-structured-main-checkpoints.json), [validation](cycle-15-validation.json), [resources](cycle-15-resource-ledger.json), [neural costs](cycle-15-neural-cost-ledger.json), [data attribution](cycle-15-data-notice.md), [failures](cycle-15-failure-census.json), [review handoff](cycle-15-annotation-handoff.json), [reproduction](cycle-15-reproduction.md).
"""
    (P / "cycle-15-results.md").write_text(results)
    package = """# Cycle 15 package matrix

| Package | Delivered evidence | Outcome |
|---|---|---|
| WP01 lossless readback | Versioned structured reader, 102 gold native structures, legacy/corrected controls, 509 triple ledger | Native structure exact; one explicit token-head projection loss |
| WP02 admission and alternatives | One broad policy, matched 32/8 caps, native per-frame hypotheses, real role choices | Candidate recall improves on exposed data; complete-frame gain not established |
| WP03 width | Six matched fits, 188/4156 features, training hashes, exact refits | Full width does not beat frozen comparator; parameter/cost difference explicit |
| WP04 relations | Matched top-one/top-two and 256 total slots, oracles, 72-record cached/native reconciliation | Small uncertain differences; support calibration blocked |
| WP05 worker/main | Authored complete-answer checks, twelve actual-main trials, startup/warmup/RPC traces, commit/monitor faults | Completion and semantic delivery scored separately; structured gate fails |
| WP06 independent review | Immutable packet audit, 20-message/10-sequence blinded pilot, exact forms/import/projection checks | Handoff complete; zero reviews and no independent-quality claim |
| Reproduction/publication | Baseline 380 and current 386 tests in detached checkouts, pinned assets, locks and artifact hashes | Source reproduction with reused environment; fork-only publication |

No optional seed/projection/cap sweeps were admitted. Production defaults, identity reversibility and disabled permanent promotion remain unchanged. No paid services, reviewer contact, default-branch merge or deployment occurred.
"""
    (P / "cycle-15-package-matrix.md").write_text(package)
    reproduction = """# Cycle 15 reproduction

The exact semantic/selection checkout is `abd09fd9e18a0af94b09058de379733dfb3cbaf8`; baseline is `1e31771663d97d7bea89ddf5238a141cf2b51b28`. Fixture provenance-group correction and supplemental verification are separate at `7263b44e0107a082ea412e455545ae56c0e95e2a`. Final publication adds reports and reporting code. Do not rewrite the selection source hashes to match later audit code.

The recorded detached checkouts are `/tmp/iter-cycle15-baseline`, `/tmp/iter-cycle15-frozen`, and `/tmp/iter-cycle15-verified`. They reuse `.venv-semantic` (Python 3.11.14), `.semantic` assets, BGE-m3 revision `5617a9f61b028005a4858fdac845db406aefb181`, and the pinned clean PeTTa runtime `/tmp/iter-cycle5-petta-clean-akvg6w11`. This is not an independent installation. Asset/profile hashes are in the encoder/model/selection locks; fresh-source and corpus hashes were verified.

All substantive commands are preserved verbatim with revision, cwd/source receipts, limits and outcome in the public resource ledger and private `.semantic/cycle-15/jobs/`. Drivers are `cycle15_data`, `cycle15_audit`, `cycle15_fits`, `cycle15_roles`, `cycle15_mechanisms`, `cycle15_relations`, `cycle15_reconcile`, `cycle15_select`, `cycle15_runtime`, `cycle15_verify`, and `cycle15_matrix`, invoked through `python -m experiments.semantic.<driver>` and the Cycle15 supervisor. Run shared-journal audits sequentially because PeTTa enforces a single owner. Worker fixture profile arguments must be absolute; relative profile paths resolve against the configuration directory.

Sequence: baseline/data audit → corrected controls/gold/ledger → paired feature preparation and six fits → independent development and two joint arms → relation/handoff diagnostics → development-only source/profile lock committed → selected 54-source regression, 36-source relations, structured fixtures and actual-main repeats → fresh source verification/reporting. The final cohort accessor requires the exact committed selection and frozen source hashes. Checkout the frozen revision to reproduce component results; later fixture-only amendments intentionally do not masquerade as that historical source.

Primary development inputs are `development-independent-v151` and `development-joint-v151`. Earlier attempts remain in the census and are not mixed into estimates. Recoveries are `structured-selected-recovery` and `regression-mechanisms-recovery`; the path/owner-lock failures are preserved. `cycle15_postfreeze --mode correction` reads actual retained journals and verifies the native Support→source-group join without mutating state. `--mode selected-refit` independently refits the retained 188D Cycle14 model on its original 8,808 rows; the new 19,591-row compressed/full-width refits remain a separate matched comparison.

The main matrix has only loaded ordinary and loaded warm correction, three repetitions each for two distinct profiles. It runs `iter.metta !(main)` with a local deterministic scripted transport, ten real tool calls, two busy CPU processes on the four assigned CPUs, five-second tool deadlines, and 240-second total batches including startup/warmup. Each trial has native queries, requests/tool responses, traces, journals, cleanup and completion receipts. Preserve truncation and unresolved-answer failures; do not substitute predicate-name checks or subtract warmup.

The absolute resource windows are historical immutable run state. Job/output names cannot be reused, and no existing timer may be reset to retry. A separately authorized future research run needs its own declared windows/output root. This report does not imply that archived commands remain admissible after their deadlines.

Private corpus text, token arrays, weights, annotation forms and native journals stay outside Git. The review handoff is `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md` and `.semantic/cycle-15/annotation-pilot-coordinator-v2.zip`; it contains training/development only. Preserve the master packet hash and sealed final split. Exact import commands are in the guide; reviewed counts remain zero until independent forms arrive.

Tests were run with `.venv-semantic/bin/python -m pytest -q` from each detached checkout. Changed modules pass Ruff; a broad scan also exposed two pre-existing unused imports in unrelated historical modules, left unchanged. Deterministic raw-score tolerance is 1e-10, encoder padding 1e-5. Native parity excludes only declared transaction hashes and OPERATION_COST telemetry, never hypotheses, scope, participants or evidence.

Publication uses `git push fork research/semantic-perception` without force. Post-commit verification compares local HEAD, `git ls-remote fork refs/heads/research/semantic-perception`, and the GitHub branch API. `.semantic/cycle-15/publication.json` records that final SHA comparison outside the commit to avoid self-reference. The final working tree must be clean.
"""
    (P / "cycle-15-reproduction.md").write_text(reproduction)
    artifacts = []
    for path in sorted(R.rglob("*")):
        if path.is_symlink() or not path.is_file() or path.name == "publication.json":
            continue
        artifacts.append(
            dict(
                path=str(path.relative_to(R)),
                bytes=path.stat().st_size,
                sha256=sha(path),
            )
        )
    public_files = {
        str(path): sha(path)
        for path in sorted(P.glob("cycle-15-*"))
        if path.name != "cycle-15-artifact-manifest.json"
    }
    source_files = [
        *Path("perception").glob("*.py"),
        *Path("experiments/semantic").glob("cycle15*.py"),
        Path("tests/test_semantic_cycle15.py"),
        Path("tools/semantic_atoms.py"),
        Path("utils.py"),
        Path("iter.metta"),
    ]
    write(
        "artifact-manifest",
        dict(
            private_root=str(R),
            private_artifacts=artifacts,
            public_artifacts=public_files,
            current_source_hashes={str(path): sha(path) for path in source_files},
            excluded="Symlink targets already pinned separately; publication.json is created only after final commit/API verification. No raw private content is copied into this manifest.",
        ),
    )


if __name__ == "__main__":
    main()
