# Cycle 16 results

Cycle 16 implements versioned native role contracts, bounded current-answer pagination and one bounded composition treatment for shared arguments and contextual references. The selected treatment passes worker semantics, but its main-loop delivery gate fails because two of its eight runs exhaust the warmup budget. These failures are engineering outcomes, not blocked annotation. Defaults and permanent ontology promotion remain off. The semantic/evaluator lock is `bfe949ca3a81febcc611a8d0fd320fff3ee2e715`; the published Cycle 15 baseline is `a9805eca106dda3084c72d8672069e14e176e815`.

| Tested profile | Exact effective profile ID |
|---|---|
| reference | `executed-profile-v16:35ae66037b32f80472428e926c4622882d88d359ec270f68315f9c1a427ca6fd` |
| learned | `executed-profile-v16:7514ebffc33d3501e13c8097332d7e7d0980640edcddf387b43979bdd81a0d7c` |
| reference-shared | `executed-profile-v16:8897e0b326c33a95c5143bfb543e1cf706aa9795e61e147f17d8b485cb1fc22f` |
| reference-binding | `executed-profile-v16:e6bf8aa41326397d5d4f2391911aab79e82431a571dd9d8ef9b0e59b8772824f` |
| reference-composition | `executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196` |

The reference and reference-composition profiles enter worker acceptance and the core main matrix; the latter also enters both journeys. The learned profile is the fixed component control and development pilot. The shared-only and binding-only profiles are development ablations. Full fields and immutable hashes are in the [selection lock](cycle-16-selection.json).

## Native and delivered meaning

The candidate passed **47/47 authored prefix checkpoints across 36 worker scenarios**, compared with **40/47** for the repaired operational reference. Each arm faithfully delivered **47/47** native snapshots through the actual tool. Development was 31/31 versus 28/31 across 24 scenarios; the twelve additional variants were sealed until acceptance. Prefix counts are not independent scenario counts or population quality estimates. No acceptance result changed the implementation, expectations or selected policy.

“Mira repaired and inspected the pump” now has two event instances with the shared patient. “Alice inspected the engine. She repaired the pump” preserves the observed pronoun and its supported antecedent. Multiple compatible antecedents remain unresolved; explicit clarification revises the existing interpretation instead of adding a favorable duplicate. The seven improved acceptance checkpoints are shared arguments and reference resolution in both wording sets, their clarification checkpoints, and dependent withdrawal in the variant sequence. The repaired reference's seven failures remain in the receipts.

A native before/after learned-control audit preserves the original `external:ARG0/ARG1` role/head predictions and one event observation while replacing their contradictory generic UNKNOWN duplicates with declared canonical slots. The authored mapping covers literal repair, inspect and overheat examples and is selected by lemma and verbal/passive form; it has no word-sense disambiguator. Other uses of those lemmas are unvalidated, and unrecognized lemmas retain schema uncertainty. The repaired learned pilot still failed four of five authored checks, so no additional learned-plus-composition arm was selected. The repaired operational reference remained the fixed comparator.

Sharing-only passes 4/6 targeted development prefixes; reference-binding-only passes 5/6; the combined treatment passes all required development prefixes. These are bounded engineering ablations, not a feature search. Clarification keeps the original Support source group: mapping, replay and repeated pages do not create independent observations. Withdrawing either the original pronoun source or the clarification invalidates the dependent interpretation, preserves unrelated-source/context evidence and historical assertions, and survives restart.

The answer consumer reconstructs mandatory occurrence components, visible source fragments, role/schema state, alternatives, source/profile versions and active evidence from returned pages. It performs a final snapshot verification. No journal read supplies missing consumer details. The synthetic 80-participant event required 15 actual tool calls, transmitted 67,336 characters, and reconstructed exactly; withdrawal invalidated the earlier cursor and history remained retrievable. Every JSON answer envelope fits 5,000 characters, including JSON escaping and envelope fields. Iter adds its existing 26-character Step timestamp label afterward; context-observation sizes are separately reported. Larger finite-budget queries may remain explicitly incomplete.

## Actual Iter main loop

| Profile / scenario | Runtime complete | Authored native correct | Faithfully delivered | Useful delivered | Calls | Charged seconds |
|---|---:|---:|---:|---:|---:|---:|
| reference / ordinary | 3/3 | 3/3 | 3/3 | 3/3 | 13, 13, 13 | 94.8, 134.6, 196.2 |
| reference / correction | 1/3 | 0/3 | 1/3 | 0/3 | 14, 0, 0 | 182.2, incomplete, incomplete |
| reference-composition / ordinary | 3/3 | 3/3 | 3/3 | 3/3 | 13, 13, 13 | 97.1, 221.0, 193.3 |
| reference-composition / correction | 1/3 | 1/3 | 1/3 | 1/3 | 14, 0, 0 | 184.1, incomplete, incomplete |


- `journey-shared`: runtime PASS; useful PASS; 13 calls; 234.7 seconds; 3 completed prefix/readback receipts.
- `journey-cursor`: runtime PASS; useful PASS; 10 calls; 218.3 seconds; 2 completed prefix/readback receipts.

Across all acceptance runs: runtime completion **10/14**, authored native correctness **9/14**, faithful final delivery **10/14**, useful delivered answers **9/14**. Candidate-only useful delivery is **6/8**. Runtime completion, semantic correctness and delivery remain separate gates. The two journeys are additional coverage, not repetitions of the historical scenarios.

All six ordinary runs passed. Correction repetitions two and three failed in both profiles during warmup, before main launch, with zero tool calls and no completed native or delivered answer. Their unfinished admitted warmup jobs remain visible in the postmortem queue receipts. The completed reference correction faithfully delivered an unresolved pronoun and therefore failed authored correctness; the completed composition correction resolved it and passed.

The shared/reference journey checked all three visible prefixes through clarification. The cursor journey observed `STALE_CURSOR`, restarted its bounded collection, withdrew the dependent PLN derivation and completed current readback after a worker restart. PLN premises changed from one to zero, old Support became inactive, and historical assertions remained available. Both current-readback checkpoints passed. These are native provenance checks, not new probability calibration.

These runs invoke `iter.metta !(main)`, persistent native workers and actual serialized tool responses under two busy CPU processes. The local model transport is deterministic and scripted; it does not measure live generative behavior. The locked ten core calls admit returned continuations and one stale restart within sixteen total calls. Five-second per-call and 240-second charged completion boundaries include readiness, warmup, probes, reconstruction and clean main exit. Teardown is separate. A missing completion milestone is reported as incomplete; the raw harness stores a 241-second failure sentinel, not a measured completion time. Read-only postmortem queue states preserve unfinished admitted work. Both development rehearsals passed; the first had an unnecessary 40-second scripted wait removed before the second. Acceptance does not claim an identical workload to Cycle 15's ten-call trials or reuse its truncation-era timing as a matched speed comparison.

## Exposed component regression

Development, 48 sources:

| Profile | Argument macro / micro F1 (TP / predicted / gold) | Role macro / micro F1 (TP / predicted / gold) | Complete-frame macro / micro F1 (TP / predicted / gold) |
|---|---:|---:|---:|
| learned | 53.61 / 57.96 (122 / 187 / 234) | 39.69 / 41.81 (88 / 187 / 234) | 13.44 / 13.02 (14 / 91 / 124) |
| reference | 52.44 / 56.28 (103 / 132 / 234) | 43.68 / 45.90 (84 / 132 / 234) | 11.96 / 12.09 (13 / 91 / 124) |
| reference-composition | 52.44 / 56.28 (103 / 132 / 234) | 43.68 / 45.90 (84 / 132 / 234) | 11.96 / 12.09 (13 / 91 / 124) |

Regression, 54 exposed sources:

| Profile | Argument macro / micro F1 (TP / predicted / gold) | Role macro / micro F1 (TP / predicted / gold) | Complete-frame macro / micro F1 (TP / predicted / gold) |
|---|---:|---:|---:|
| learned | 52.11 / 54.99 (135 / 216 / 275) | 36.80 / 39.92 (98 / 216 / 275) | 11.02 / 11.49 (15 / 115 / 146) |
| reference | 45.45 / 49.07 (106 / 157 / 275) | 36.10 / 39.35 (85 / 157 / 275) | 13.54 / 13.03 (17 / 115 / 146) |
| reference-composition | 45.45 / 49.07 (106 / 157 / 275) | 36.10 / 39.35 (85 / 157 / 275) | 13.54 / 13.03 (17 / 115 / 146) |

The treatment's native component sets and frozen global selection/identity/relation payloads match the repaired reference on all 48 development and 54 regression sources. Argument, role and complete-frame deltas are zero; 10,000 paired source bootstrap resamples (seed 16, three-endpoint alpha .05/3) give [0, 0] intervals for these differences. Micro estimates pool counts. The known unmatched token-head loss remains in the denominators. These head-based component metrics do not measure the improved contextual binding or complete-answer delivery, and the low complete-frame scores remain a limitation. No fresh UP/Re-DocRED cohort was established. Fixed relation tests and immutable historical relation receipts were retained; no new relation benchmark sweep was run.

## Verification, costs and limits

The fresh detached source checkout passed **391 tests**, versus 386 at the pinned baseline. It reused the installation and assets. Worker/offline parity matched 642 native atoms with only Delta transaction hashes and OPERATION_COST telemetry excluded. Cancellation-before-publication, lost-ack replay, stale publication rejection, deduplication, restart and rebuild passed. Ten deliberately corrupted whole answers were rejected; missing/mixed/repeated pages and false completion also fail the transport tests. Frozen raw scores matched the baseline exactly on 128 cached rows. Fresh/evicted and prefix pooling drift was zero; padding drift was 7.62939453125e-06 within the separate 1e-5 tolerance. No model fits were performed. Existing PLN strength/confidence terms were retained as internal calculus values, not newly calibrated probabilities.

Recorded peak registered RSS was 7.76 GiB; maximum new artifacts 0.85 GiB; minimum free output disk 432.91 GiB; maximum retained sampling gap 2.044 seconds. Paid API/GPU spend was $0. The ledger retains every failed attempt, startup/warmup, sampling and cleanup receipt. Sampled CPU is incomplete at transient tails; direct-owner RPCs and full-suite neural counters are not fully instrumented. Static editing/reporting work is outside experiment wall-time totals. Zero paid spend is not zero local cost.

Coverage is intentionally narrow. Mapping requires audited literal frames; the reference rule uses a unique compatible subject within authenticated source/context and abstains on ambiguity, quotation, explicit nonidentity or bound overflow. It does not infer gender or calibrated confidence. Dependency retraction is conservative across interpreted supports in a source message; unrelated-source/context preservation was tested, while minimal retraction within a mixed message is not established. The scripted journeys do not establish natural dialogue quality. Tool-size and call limits remain finite.

Independent reviewed messages and sequences remain **zero**. Calibration, selective commitment and independent graph/query utility are **BLOCKED_ANNOTATION**. The unchanged 300-dialogue packet and existing 20-message/10-sequence pilot have one coordinator entry point, `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md`, with the version 16 projection supplement in the handoff document. No new queue, reviewer contact, paid review or self-certified labels were introduced. Missing attribution coverage and unreviewed unresolved prefixes remain limitations.

Evidence: [gates](cycle-16-gates.json), [worker checks](cycle-16-worker-results.json), [main runs](cycle-16-main-results.json), [components](cycle-16-components.json), [native role audit](cycle-16-native-role-audit.json), [transport stress](cycle-16-transport-audit.json), [validation](cycle-16-validation.json), [resources](cycle-16-resource-ledger.json), [costs](cycle-16-costs.json), [failures](cycle-16-failure-census.json), [annotation handoff](cycle-16-annotation-handoff.md), [reproduction](cycle-16-reproduction.md).
