# Cycle 19 — native reference resolution and complete contextual delivery

R19 completes 5/6 core workflows across 6/6 valid runtime pairs. S19 completes 0/2 inherited journeys and 1/1 new local-only journey. Full accumulated-history confirmations: 0/2. Research runtime qualification: **False**; S19 qualification: **False**. Defaults remain off and v16 remains the semantic fallback.

S19 shares one native resolver across initial binding, clarification and recovery. Typed current role projections and occurrence epochs distinguish active mappings from historical references; supported local-only identities can clarify without fabrication or global equality. R19 performs one bounded normal channel intake when a requested message is absent, acknowledges the immutable admitted payload, and keeps admission separate from semantic readiness.

The old withdrawal timeout did not reproduce in the frozen fresh/38-prefix diagnostic. No timeout or dependency optimization was introduced. Two full post-freeze history attempts provide separate evidence below; the historical failure remains recorded.

| Actual-main run | Final status | Core actions | Tool calls | Charged seconds | Complete within bounds |
|---|---|---:|---:|---:|---|
| acceptance-pair-0-R18 | CURRENT_COMPLETE | 10 | 13 | 81.279 | True |
| acceptance-pair-0-R19 | CURRENT_COMPLETE | 10 | 13 | 78.448 | True |
| acceptance-pair-1-R19 | CURRENT_COMPLETE | 10 | 13 | 77.425 | True |
| acceptance-pair-1-R18 | CURRENT_COMPLETE | 10 | 13 | 80.329 | True |
| acceptance-pair-2-R18 | CURRENT_COMPLETE | 10 | 13 | 78.059 | True |
| acceptance-pair-2-R19 | CURRENT_COMPLETE | 10 | 13 | 75.127 | True |
| acceptance-pair-3-R19 | INCOMPLETE | 9 | 16 | 236.074 | False |
| acceptance-pair-3-R18 | CURRENT_COMPLETE | 10 | 16 | 232.197 | True |
| acceptance-pair-4-R18 | CURRENT_COMPLETE | 10 | 16 | 234.334 | True |
| acceptance-pair-4-R19 | CURRENT_COMPLETE | 10 | 16 | 223.973 | True |
| acceptance-pair-5-R19 | CURRENT_COMPLETE | 10 | 16 | 221.039 | True |
| acceptance-pair-5-R18 | CURRENT_COMPLETE | 10 | 16 | 220.940 | True |
| acceptance-S19-journey-recovery | INCOMPLETE | 0 | 24 | 156.172 | False |
| acceptance-S19-journey-concurrent | INCOMPLETE | 0 | 21 | 115.133 | False |
| acceptance-S19-journey-local | CURRENT_COMPLETE | 0 | 22 | 114.625 | True |

The first R19 correction attempt delivered the correct current answer but completed only nine of ten mandatory actions at sixteen calls. Recovery delivered all three correct prefixes, then restarted the worker with only the final-send slot left. Its reservation retained the earlier reader CURRENT state and counted zero post-restart verification calls; terminal INCOMPLETE was honest, but this reservation gap fails G3. Concurrent delivery correctly rejected the stale cursor and delivered two prefixes, then stopped because four calls could not cover three remaining pages, verification and send. These fixed acceptance failures were not retried. The small local-only journey delivered all three prefixes and a final CURRENT_COMPLETE at 22 calls; its native observer confirmed an existing local reference and no role-head mapping before clarification.

| Cohort | Completed / planned | Correct full contract | Failed transitions | Blocked | Unexecuted |
|---|---:|---:|---:|---:|---:|
| acceptance-development-S19 | 24/24 | 24 | 0 | 0 | 0 |
| acceptance-variants-S19 | 24/24 | 24 | 0 | 0 | 0 |
| history-confirmation-1 | 57/60 | 57 | 1 | 2 | 0 |
| history-confirmation-2 | 37/60 | 37 | 1 | 22 | 0 |
| acceptance-legacy-S19 | 47/47 | 47 | 0 | 0 | 0 |
| acceptance-reference_development-S19 | 8/8 | 8 | 0 | 0 | 0 |
| acceptance-reference_variants-S19 | 8/8 | 5 | 0 | 0 | 0 |
| acceptance-variants-S18 | 23/24 | 23 | 1 | 0 | 0 |
| acceptance-reference_development-S18 | 4/8 | 4 | 2 | 2 | 0 |
| acceptance-reference_variants-S18 | 6/8 | 3 | 1 | 1 | 0 |

History confirmation 1 was scheduled to supply sixty distinct historical coverage checkpoints; confirmation 2 is a separate required attempt, not sixty new examples. Confirmation 1 failed at checkpoint 58 after 57 correct checkpoints, blocking two. Confirmation 2 failed at the original checkpoint 38 after 37 correct checkpoints, blocking 22. Both failures occurred during the existing three-second cancellation cleanup. The second exact withdrawal transaction was committed and its native Delta readback succeeded after the client timed out; the worker did not complete the transition or deliver a final answer. No write was retried and no timeout limit was increased. [History integrity](cycle-19-history-integrity.json) preserves this acknowledgement reconciliation, available boundary checks, same-message unrelated Support identities, pending recovery and scheduled restarts. [Cohort accounting](cycle-19-cohort-results.json) preserves candidate sets/order/versions, accepted bindings and delivered fidelity. S18 control failures retain their dependent blocked suffixes while later independent sequences continue.

The focused development reference cohort improves from four completed/correct checkpoints, two failed clarifications and two blocked withdrawals in S18 to 8/8 correct in S19. The large focused variant also clarifies and withdraws correctly in S19. The small variant remains incorrect in both arms: the unchanged admission policy labels Lena, Iris and Nia NOT_SUBJECT, admits only Mira instead of the four expected subjects, and makes a unique commitment. All three pronoun/clarification/withdrawal checkpoints are incorrect despite faithful delivery. S19 therefore completes eight reference-variant checkpoints but passes only five; S18 completes six, passes three, fails one transition and blocks one. These inherited admission failures are distinguished from the shared resolver's supported local/role outcomes. They still fail the complete reference-cohort requirement and worker gate. Expectations and admission revision 2 were not changed after exposure.

Paired penalized mean seconds, R18 → R19: 154.523 → 152.669. Ordinary: 79.889 → 77.000; correction: 229.157 → 228.337. All unsuccessful valid attempts receive 240 seconds; invalid/unexecuted cells remain unavailable. Cost nonregression observed: True. This is descriptive paired engineering evidence, not a population speed claim. Cycle 18's historical cost gate remains failed; the prospective Cycle 19 objective is functional delivery within unchanged budgets.

The frozen harness's charged completion field ends at the final native probe. Its separate seconds field includes cleanup; both are checked against 240 seconds in the report. Cleanup-inclusive penalized means, R18 → R19, are 155.531 → 153.527 seconds. All fifteen main attempts stayed within that full wall-time bound. All captured answer envelopes stayed at or below 4,997 characters; transcript timestamp prefixes are outside the serialized JSON envelope. Recovery and local delivery each used twelve page requests and three verification requests; recovery still needed revalidation after its restart. Concurrent delivery used seven page requests and three verification requests, including the stale-cursor check. Per-run helper, intake, model-iteration and native-cost counters remain separate in the machine-readable main report.

The concurrent development rehearsal passed at 24 calls. The original sixteen-candidate local rehearsal delivered two correct prefixes and stopped INCOMPLETE at 22 calls when three slots could not cover three pages, verification and send. That failure is preserved. A separately authored four-candidate case verified the same local-only native path before the final journey was frozen; no third rehearsal was run. Large and small cases remain in both reference cohorts.

Fresh detached suite: PASS, 412/412 tests passed. Component source counts: {'development': 48, 'regression': 54}. Pinned asset/raw-score verification is retained in [validation](cycle-19-validation.json), together with fresh/evicted neural checks, parity, faults and every diagnostic. Two initial observer failures, one query-bound fault, the initial readback failure and both unit-fixture errors were retained before their bounded follow-ups.

Resource peak sampled aggregate RSS: 2.319 GiB; maximum retained sample gap: 1.674 seconds. Registered CPU: 6798.5 seconds. Fits, paid API and GPU spend: zero. Detailed [resource ledger](cycle-19-resources.json), [native/neural counters](cycle-19-compute-costs.json), and [main costs/intake accounting](cycle-19-main-results.json) retain failures, unavailable detailed counters for untraced tests, and nested timing caveats.

Independent reviews remain zero. The unchanged pilot has 20 standalone messages, 10 sequences, 30 groups and 168 visible turns. Authored/exposed fixtures, deterministic local completion transport, shared installed assets and uncontrolled external host load limit the conclusions. No ontology promotion, deployment or default change is implied.

See [architecture audit](cycle-19-architecture-audit.md), [native contract](cycle-19-atom-contract.md), [work packages and gates](cycle-19-package-matrix.md), and [reproduction](cycle-19-reproduction.md).
