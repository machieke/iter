# Cycle 15 results — candidates are not complete propositions

Cycle 15 implements broader bounded role admission, matched compressed/full-width readouts, genuine head/role alternatives, lossless native answers and a usable independent-review handoff. The measured new treatments did **not** improve complete frames over the frozen learned control. The development-selected profile is **`context-10-0/independent`**, `executed-profile-v14:11727d81a0a79d7bc430c3f624174aba93f910a4f6def89d6bc209eeff80081b`. It remains opt-in; production defaults and permanent ontology promotion are off. No ontology, encoder, alignment or optimizer sweep was added.

The semantic/source lock is `abd09fd9e18a0af94b09058de379733dfb3cbaf8`, selected from implementation `f988b69aa8aa3e01ff3149de64d38bad0899c823`. Baseline is published Cycle 14 `1e31771663d97d7bea89ddf5238a141cf2b51b28`. A separately verified fixture-only provenance correction is recorded at `7263b44e0107a082ea412e455545ae56c0e95e2a`; frozen receipts and source hashes remain unchanged. Actual-main trials ran the immutable frozen checkout.

## Population and faithful readback

The exposure audit found no untouched UP or Re-DocRED test source groups. Fresh confirmation is `UNAVAILABLE_FRESH_COHORT`, against the locked target 96/minimum 30. Training remains legitimate reuse: 256 UP sources, of which 253 supply the matched 19,591 training rows; development has 48 sources. The previously exposed 54 Cycle 14 UP final sources and 36 Re-DocRED sources are explicitly regression. There are zero independently reviewed contextual labels.

The reader preserves event identity, every role participant/occurrence/component, roleset metadata where annotated, scope, active evidence, resolution and separate historical alternatives. Reopening frozen controls changes no native atoms. Gold native structure and required field recovery is exact on all 48 development and 54 regression examples: 270 events and 509 role triples. The UP token-head projection is exact on 101/102 sources. One regression head `[10,14]` does not match a parser token; the full native span survives, but one attachment/role and its affected grouping remain misses. Unannotated full argument spans and scope are explicit, not inferred gold. Gold serialization tests representation, not extraction quality.

## Admission, width and joint decisions

All percentages below are F1. Development uses the corrected reader throughout:

| Profile | Attachment macro / micro F1 | Role macro / micro F1 | Grouping macro / micro F1 |
|---|---:|---:|---:|
| reference | 52.44 / 56.28 | 43.68 / 45.90 | 11.96 / 12.09 |
| context-10-0/independent | 53.61 / 57.96 | 39.69 / 41.81 | 13.44 / 13.02 |
| admission-only | 51.99 / 54.48 | 33.15 / 33.10 | 5.00 / 3.72 |
| compressed-1-0/independent | 52.44 / 54.36 | 37.01 / 38.00 | 6.32 / 5.58 |
| full-100-0/independent | 51.64 / 56.58 | 36.51 / 41.15 | 8.73 / 8.37 |
| compressed-1-0/joint | 52.54 / 54.70 | 37.41 / 38.67 | 6.32 / 5.58 |
| full-100-0/joint | 51.36 / 56.19 | 37.04 / 41.15 | 8.73 / 8.37 |


On identical automatic trigger populations and cap 32, broad registered-head admission raises usable attachment recall from 60.82% to 77.35% macro (+16.53 points; adjusted 99% paired-source interval +9.10 to +25.21). Micro recall is 140/234 → 185/234 (59.83% → 79.06%). This is useful development evidence, not a fresh gate pass. With frozen weights, correct active attachments rise 122 → 158, but predicted attachments rise 187 → 346; role and complete-frame F1 fall. Retaining occurrences is not enough to assign their event roles correctly.

The frozen learned-control development ledger covers 211 unique heads, 234 attachments and 234 role triples. First failures: trigger 49, kind eligibility 45, attachment 18, role label 34, complete grouping 66; 22 pass all stages. Regression covers 238 heads and 275 attachments/triples: trigger 65, registration/head mapping 1, kind 51, attachment 23, label 37, grouping 71; 27 pass. Overlapping reasons and strata remain in the per-source ledgers. The sixteen-head composer bound is per current trigger/view and is nonbinding on the eight-head learned path. An active output bound alone is not claimed as a causal loss; historical bound activation timing was not instrumented.

Compressed 188D and full 4156D fits use identical rows, labels, source hashes and 1024D token states, with training-only normalization, seed 0 and regularization 1/10/100. Weight counts are 6,048 versus 133,024, excluding normalization vectors. Feature construction takes 3.60 seconds and all six fits about 60 supervised seconds, with zero new encoder forwards. The full-width model has both more information and more parameters. Best conditional gold-trigger role F1 is 45.94% compressed versus 43.80% full. Automatic native grouping is somewhat higher for full-100 than compressed-1, but both are below the frozen control. No width-driven contextual-quality gain is established. Injection retaining false candidates, gold-only candidates and label replacement are reported separately; the label oracle retains unmatched predictions and may expose multiple gold labels on a matched head.

Joint/independent comparisons match all candidates, scores, top-two labels, unattached/unresolved and coexisting-label options, and eight final heads. Across 182 frames, joint choice changes 13 assignments (4 compressed, 9 full), but grouping F1 is unchanged. Actual nonneutral factor evaluations are 968 and 991; expansions are 62,737 and 55,041. There are 44 small exact cases; forcing the same beam gives zero objective gap on those cases only. The remaining 138 frames use beam eight; their optimality gap is unknown. All admitted heads (up to 32) reach assignment before final truncation. No blanket one-per-role or shared-argument ban is imposed.

## Frozen regression and relationships

| Profile | Attachment macro / micro F1 | Role macro / micro F1 | Grouping macro / micro F1 |
|---|---:|---:|---:|
| reference | 45.45 / 49.07 | 36.10 / 39.35 | 13.54 / 13.03 |
| context-10-0/independent | 52.11 / 54.99 | 36.80 / 39.92 | 11.02 / 11.49 |
| selected-rerun | 52.11 / 54.99 | 36.80 / 39.92 | 11.02 / 11.49 |


The selected rerun reproduces the frozen learned comparator; this is not a semantic gain. The operational reference has higher grouping on regression, but final results do not alter selection. Global selection IDs/scores and full native identity-binding records match the frozen controls on all 48 development and 54 regression sources.

Both frozen relation scorers use the same global256 pair plan, positive-score acceptance and total 256 triple budget. Regression top-one macro F1 is 5.81% reference versus 5.86% evidence; top-two is 5.42% versus 5.41%. Adjusted intervals include zero. Conditional top-one accuracy, top-two hit rate and emitted hit/F1 are separate; top-two may exhaust slots on earlier pairs. Unmatched endpoints, reversals, wrong predicates, abstentions and annotation-relative oracles remain counted. Positive-only labels do not establish unsupported pairs or calibrate NONE/support.

The previous cached/native discrepancy is reconciled on 72 saved integrated records. Cached endpoint rows omit dependency flags used by integrated execution; columns 390,391,396,397 change. Matching those flags and the native exact single-component endpoint projection reproduces pair sets, labels, counts and raw scores (maximum difference 1.55e-15). This explains the discrepancy without changing either frozen model or rewriting earlier scores.

## Structured answers and actual main execution

The structured-answer gate **fails**. The reference passes 11/12 authored worker/query cases, failing shared-argument extraction. The selected learned profile fails the eleven answer cases because generic UNKNOWN slots coexist with external roles, with additional coordinated/shared-argument losses. Explicit clarification does not remove these unresolved slots. The frozen receipt also reports a correction-check failure: it compared Evidence IDs with PLN source-group stamps. A separate native Support join proves affected evidence/derivations are withdrawn, history retained and unrelated evidence unchanged. The checker-only amendment and original receipt are both published; it does not rescue the overall answer gate. Authored cases are not independent semantic gold.

Actual entrypoint is `iter.metta !(main)` with deterministic local transport, two controlled CPU-load processes and ten planned calls. It does not measure live generative quality. Reference and selected profiles differ, so all twelve trials are required. 12/12 complete the runtime gate, 120 tool calls are recorded, maximum call 1.127s and maximum charged completion 134.71s against five/240 seconds. Startup and warmup stay inside the boundary; cleanup wall time is separately retained.

| Trial | Completion | Charged native completion (s) | Native correct | Delivered correct |
|---|---|---:|---|---|
| ref-ordinary-0 | PASS | 69.32 | True | False |
| sel-ordinary-0 | PASS | 69.83 | False | False |
| ref-correction-0 | PASS | 131.50 | False | False |
| sel-correction-0 | PASS | 134.71 | False | False |
| ref-ordinary-1 | PASS | 69.16 | True | False |
| sel-ordinary-1 | PASS | 68.88 | False | False |
| ref-correction-1 | PASS | 130.92 | False | False |
| sel-correction-1 | PASS | 129.28 | False | False |
| ref-ordinary-2 | PASS | 68.91 | True | False |
| sel-ordinary-2 | PASS | 69.98 | False | False |
| ref-correction-2 | PASS | 130.27 | False | False |
| sel-correction-2 | PASS | 133.39 | False | False |


Native correctness and delivery differ. 3/12 final native states match the authored complete expectation; 0/12 deliver a complete matching structured answer through actual tool responses. The unchanged `MAX_TOOL_OUTPUT_CHARS=5000` truncates structured JSON, explaining missing delivery even where native state is correct. The historical predicate-name/substring metrics are retained under legacy names and cannot substitute for complete delivery. No output limit was enlarged after failure. Availability timestamps are first observed matches at ten bounded checkpoints, not a claim about the unobserved earliest instant.

Warm correction retains the original long warmup input and in-flight cancellation. Per-trial readiness, registration, preparation, RPC, queue progress, main launch/exit, native availability and actual delivery are in the timing artifacts. RPC/preparation/progress durations overlap and must not be added. In the first reference repeat, warmup is 58.06s, with 9,087 native RPCs totaling 52.25s and one encoder forward; main launches at 70.73s and completes at 131.50s. This diagnoses the charged pre-ingress work without attributing the entire historical 177.6s delay to neural encoding or retroactively passing Cycle 14's failed trial.

## Verification, failures, cost and independent review

Published baseline: 380 tests. Frozen and post-correction detached checkouts: 386 tests each, reusing pinned assets/environment. Worker/offline parity compares 649 native atoms under only transaction-hash/operational-timing exclusions. Fresh/evicted inference drift is zero; padding drift 7.63e-6 meets its separate 1e-5 tolerance. Matched-width refits have zero drift; the retained Cycle 14 model refit has maximum parameter drift 3.10e-13 and raw-score drift 1.62e-14, within 1e-10. Cancellation, stale versions, lost durable-publication acknowledgement/replay, exact restart/rebuild and escaped-child cleanup after monitoring loss pass.

All failed/interrupted attempts remain in the census (6 failed/interrupted supervisor jobs outside the planned fault, plus the intentional monitor-loss target). They include the missing pilot output directory, relation tuple normalization, seven overlong hypothesis publications in each of two early attempts, transient vector-rename monitoring failure, deliberate recovery termination, relative fixture path and journal-owner contention. Schema 3 publishes complete per-frame hypotheses in lossless 32,000-character chunks under unchanged native limits; the primary development comparison is rerun in full. No failed cell is silently omitted from the attempt history. Semantic failures remain separate from process success.

Absolute windows begin 2026-12-15 08:09:32.935 UTC: neural deadline 12:09:32.935, numerical 16:09:32.935; neither resets. Limits are 16 GiB RSS, 6 GiB new artifacts, minimum 20 GiB free disk, five-second maximum sampling gap and two inference threads. Peak registered RSS 4.116 GiB, maximum sampled new artifacts 1.316 GiB, minimum free disk 20.811 GiB and maximum retained gap 1.452s. Sampled CPU is approximate and includes controlled load; missing final tails, early CPU samples and unsupervised lightweight report bookkeeping are explicit. Interrupted neural tails are lower bounds, never zero-filled. Per-operation native timings, forwards/tokens, fit costs and solver expansion counts are retained; isolated offline pooling/readout/assignment wall-time counters were not retained, so end-to-end arm times are not presented as isolated inference benchmarks. Paid API/GPU spend is $0, not zero local cost.

The immutable 300-dialogue MultiWOZ packet is unchanged. A private blinded pilot supplies 20 messages, 10 sequences, prefix-specific text/forms, instructions, provenance/license and adjudication templates. Attribution cues are absent in the tentative pilot coverage audit; unsupported/genuinely unresolved coverage requires human review. Coverage tags are sampling aids, not gold. No reviewers were contacted and reviewed counts remain zero. Calibration, selective commitment, independent graph/query quality and real task utility remain `BLOCKED_ANNOTATION`. The next human action is assignment of blinded prefixes and return of completed immutable forms; no final labels were used for selection.

Evidence: [gates](cycle-15-gates.json), [role comparisons](cycle-15-role-comparisons.json), [regression](cycle-15-role-regression.json), [mechanisms](cycle-15-mechanisms-development.json), [relations](cycle-15-relation-comparisons.json), [runtime attempts](cycle-15-runtime-attempts.json), [timing breakdown](cycle-15-runtime-breakdown.json), [delivery](cycle-15-structured-main-checkpoints.json), [validation](cycle-15-validation.json), [resources](cycle-15-resource-ledger.json), [neural costs](cycle-15-neural-cost-ledger.json), [data attribution](cycle-15-data-notice.md), [failures](cycle-15-failure-census.json), [review handoff](cycle-15-annotation-handoff.json), [reproduction](cycle-15-reproduction.md).
