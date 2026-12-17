# Cycle 18 results

The frozen experiment completes **6/6 R18 core runs** and **1/2 S18 lifecycle journeys**. Gates: **4 pass, 4 fail, 2 blocked**. R18 is not qualified under the conjunctive runtime rule. The retained runtime is R17/R2. S18 remains ineligible; the selected v16 reference-composition semantics remain the baseline. S17 is not promoted. Defaults and permanent identity promotion remain off.

Freeze: `c168f167c8e229e222ea2f87c477fd0002346336`. R17 is the exact nominated R2 runtime `7a644b41992754ddc765b4db7782cd72fb43cf43` with the original frozen consumer/harness. R18 production variant 2 is pinned separately at `ed1c46c3548ff64415d3875f3815d503f4a4cb5b`; it preserves the v16 semantic profile. S17 control and S18 use the common new production consumer. No encoder/parser/model, fitting, role-vocabulary or global-selection changes were made.

## Actual-main delivery and cost

All fourteen cells retain their frozen schedule and original inputs, warmup, running-status replacement, scopes and obligations. Core/journey caps are 16/24 calls, five seconds per helper, 240 charged seconds and 5,000 characters per semantic answer envelope. Valid failed attempts cost 240 seconds; invalid or unexecuted comparisons remain unavailable. There are 6/6 valid core pairs. Overall mean penalized cost is **150.871 seconds for R17** and **142.447 seconds for R18**. Successful-pair timing ratios and raw paired costs are reported separately in [main results](cycle-18-main-results.json). These are controlled finite trials, not population speed or reliability estimates.

| Cell | Native correct | Delivered correct / faithful | CURRENT receipt observed | Core actions / calls | Final status | Charged / penalized seconds | Valid |
|---|---|---|---|---|---|---|---|
| acceptance-pair-0-R17 | True | True / True | True | 10 / 13 | CURRENT_COMPLETE | 68.880 / 68.880 | True |
| acceptance-pair-0-R18 | True | True / True | True | 10 / 13 | CURRENT_COMPLETE | 70.822 / 70.822 | True |
| acceptance-pair-1-R18 | True | True / True | True | 10 / 13 | CURRENT_COMPLETE | 70.844 / 70.844 | True |
| acceptance-pair-1-R17 | True | True / True | True | 10 / 14 | CURRENT_COMPLETE | 68.971 / 68.971 | True |
| acceptance-pair-2-R17 | True | True / True | True | 10 / 14 | CURRENT_COMPLETE | 68.806 / 68.806 | True |
| acceptance-pair-2-R18 | True | True / True | True | 10 / 13 | CURRENT_COMPLETE | 69.142 / 69.142 | True |
| acceptance-pair-3-R18 | True | True / True | True | 10 / 16 | CURRENT_COMPLETE | 215.761 / 215.761 | True |
| acceptance-pair-3-R17 | True | True / True | True | 9 / 16 | NOT_DELIVERED | 220.805 / 240.000 | True |
| acceptance-pair-4-R17 | True | True / True | True | 10 / 16 | CURRENT_COMPLETE | 218.566 / 218.566 | True |
| acceptance-pair-4-R18 | True | True / True | True | 10 / 16 | CURRENT_COMPLETE | 212.492 / 212.492 | True |
| acceptance-pair-5-R18 | True | True / True | True | 10 / 16 | CURRENT_COMPLETE | 215.621 / 215.621 | True |
| acceptance-pair-5-R17 | True | True / True | True | 9 / 16 | NOT_DELIVERED | 214.742 / 240.000 | True |
| acceptance-S18-journey-recovery | True | True / True | True | n/a / 24 | CURRENT_COMPLETE | 143.596 / 143.596 | True |
| acceptance-S18-journey-concurrent | True | False / False | True | n/a / 21 | INCOMPLETE | 110.171 / 240.000 | True |

The concurrent acceptance journey ended with 2 completed prefixes. Its last reservation had 4 calls left but required 5: 3 pages, 1 verification and 1 mandatory final action. It sent a truthful INCOMPLETE instead of claiming the correct native terminal state had been delivered.

`None`/unavailable means no corresponding observation; a missing check is not a measured incorrect graph. A clean process exit, correct native graph, faithful reconstruction and complete required delivery are separate outcomes. Honest `INCOMPLETE` fails the delivery target. Full reconstructed documents may be assembled for final send; each semantic transport response retains the original envelope cap.

The [delivery audit](cycle-18-main-delivery-audit.json) separates observed CURRENT receipts, final-answer freshness metadata, mandatory-action completion and prefix checks. A CURRENT observation at an earlier prefix does not establish final freshness; absent metadata remains null.

| Scenario | R17 penalized mean | R18 penalized mean |
|---|---:|---:|
| ordinary | 68.886 | 70.269 |
| correction | 232.855 | 214.625 |

G4 fails because the R18 penalized mean increases in ordinary. Better overall penalized cost or complete core delivery cannot override this frozen scenario requirement; R17/R2 remains the runtime comparator.

## Candidate inventories and native revision

Counts below aggregate errors across checkpoints; repeated candidates across prefixes count repeatedly. S17's absent new metadata is reported separately from actual inventory errors. An out-of-set candidate can also fail the expected version map; that alone does not establish a stale native source version. Expected spans and ordering were locked independently of the parser/resolver.

| Cohort / arm | Recorded / required prefixes | Exact inventories / observed inventories | Missing / extra candidates | Event-correct prefixes | Faithful prefixes |
|---|---:|---:|---:|---:|---:|
| development / S17 | 24 / 24 | 5 / 15 | 112 / 3 | 21 | 24 |
| development / S18 | 24 / 24 | 15 / 15 | 0 / 0 | 24 | 24 |
| historical_exposed / S17 | 60 / 60 | 40 / 44 | 58 / 4 | 60 | 60 |
| historical_exposed / S18 | 60 / 60 | 44 / 44 | 0 / 0 | 60 | 60 |
| new_authored_variants / S17 | 24 / 24 | 5 / 15 | 122 / 3 | 19 | 24 |
| new_authored_variants / S18 | 5 / 24 | 3 / 3 | 0 / 0 | 5 | 5 |

The final admission revision repairs the controlled development inventories and the historical exposed long-name cases while preserving final-sixteen ordering, truthful overflow and unresolved ambiguity. All 47 S18 legacy checkpoints passed. The 48-source development and 54-source exposed component comparisons retain all changed-output records in [component results](cycle-18-components.json); no cases are excluded after results.

**The new S18 variant cohort failed at its sixth checkpoint.** Five checkpoints completed; the clarification checkpoint failed, and eighteen later checkpoints were not executed. Lena was already present in the complete sixteen-candidate inventory, but its durable native identity was `OCCURRENCE_LOCAL_ONLY`. The unchanged revision path requires exactly one `ROLE_HEAD_ONLY` Reference and raised `REVISION_REFERENCE: ambiguous antecedent native identity`. This is an admission-to-native-projection failure, not a missing-candidate observation at the preceding checkpoint. The [journal-backed audit](cycle-18-variant-failure-audit.json) preserves the evidence. No repair or retry replaces the frozen failure, and observed exact subsets cannot establish a full variant pass.

The initial combined historical S18 run also failed on an original-source withdrawal RPC after 37 correct, faithfully delivered checkpoints. Its first thirty checkpoints form the original development cohort. A separate original thirty-prefix variant cohort completed, repeating seven already observed prefixes and supplying twenty-three remaining ones. These are sixty distinct checkpoints, not sixty-seven, and the combined-run failure remains retained. See [paired inventories](cycle-18-candidate-comparisons.json), [all worker attempts](cycle-18-worker-results.json), and [cohort accounting](cycle-18-exposed-cohort-plan.json).

## Retained development and integrity evidence

The first runtime rehearsal reconstructed the correct correction answer but exceeded 240 charged seconds before completing all obligations. The second and final rehearsal observed in-flight correction, rejected the stale cursor and delivered two required prefixes, then sent `INCOMPLETE`: after twenty calls, three pages, verification and final send required five calls while only four remained. It stopped after 21 calls and 116.676 charged seconds; its maximum helper lifetime was 3.699 seconds. Both failed rehearsals remain in [rehearsal receipts](cycle-18-rehearsals.json). There were two cumulative runtime variants, two main rehearsals and six targeted diagnostic executions.

Initial admission revision 1 passed 20/24 development checkpoints. The stage audit found a narrowly embedded list `appos` edge; revision 2 repaired those four checkpoints without changing expected spans or sets. Diagnostic 3 failed because its direct native fixture omitted withdrawal handling; the original failure remains, and diagnostic 6 completed the corrected six-checkpoint procedure. Final checker corruption controls also re-score those saved native views without new inference or another native diagnostic.

Readiness is shared between the bounded wait and returned status. The development helper diagnostic measured a near-boundary transition, failures, version mismatch and omitted status records, with a 2.863-second maximum helper lifetime. Its prototype profile differs from final S18; its recorded readiness/runtime source bytes match the final affected implementation. Final profile/error handling, current receipt validation and serialized transport are separately covered by the final suite and profile/parity checks. Pre-freeze diagnostics remain development evidence, with original source snapshots and dirty-worktree status retained; they are not relabeled fresh frozen trials.

The fresh detached full suite passed with **403 passing tests**. R17/R18 legacy native views match at 47/47 checkpoints; full semantic atom equality is `True`. Only Delta transaction hashes and OPERATION_COST timing are excluded. [Validation](cycle-18-validation.json) records profile dispatch, source/Support preservation, alternative justifications, original withdrawal, inventory invalidation, lost acknowledgement, restart/rebuild, model/parser hashes, unchanged raw-score controls and fresh/evicted inference. Raw-score tolerance remains `1e-10`, with separate `1e-5` padding tolerance. Passing controls do not erase the two retained native worker failures.

## Independent evidence, resources and limits

Actual independently reviewed messages: **0**. Reviewed sequences: **0**. Existing pilot/import mechanics were checked with marked fixtures; no new packet, queue, coordinator bundle, reviewer contact or purchased review was created. The existing pilot has twenty standalone messages plus ten sequences. Independent contextual quality, calibration, selective commitment and graph/query utility remain `BLOCKED_ANNOTATION`. See the [review blocker](cycle-18-annotation-blocker.json) and locked import protocol.

Paid API/GPU spend is **$0** and fits are **0**. Sampled local CPU accounting is 5934.86 seconds, and summed supervised job wall time is 8761.29 seconds; these are not interchangeable with elapsed time. Maximum sampled registered RSS was 3.348 GiB; maximum sampled new artifacts 1.785 GiB; minimum free disk 351.823 GiB; maximum retained sampling gap 1.918 seconds. CPU tails, editing, orchestration and reporting are incompletely measured. Nested RPC/evaluation/helper/wait durations must not be added to charged completion time. Missing counters remain unknown. [Resource ledger](cycle-18-resource-ledger.json) and [operation costs](cycle-18-operation-costs.json) retain commands, builds, waits, pages, reservations, forwards, retries and cleanup.

The absolute inference window remains 2026-12-17 11:16:03.977672–15:16:03.977672 UTC, with a twenty-minute reserve; the numerical window ends at 19:16:03.977672 UTC and does not extend inference admission. Evidence is local at `/data/iter-cycle18-20261217`. Models, licensed/private inputs, vectors, reviewer details and journals remain outside Git; public artifacts contain permitted authored fixtures, numeric evidence and hashes.

This is deterministic local transport through real `iter.metta !(main)`, not a test of autonomous LLM planning or population language quality. Authored variants and exposed benchmarks are engineering evidence. The fresh checkout reuses pinned installed assets and is not an independent installation. OS caches and external host load are uncontrolled. R18 may qualify independently of S18; no failed S18 outcome promotes S17. See the [package matrix](cycle-18-package-matrix.md), [reproduction guide](cycle-18-reproduction.md), [frozen selection](cycle-18-selection.json), and [artifact manifest](cycle-18-artifacts.json).
