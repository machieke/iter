# Cycle 17 results

The opt-in published baseline is retained. The implemented runtime and revision treatments remain available for research, but did not satisfy the required research gates. Defaults and permanent promotion remain off. The semantic/evaluator freeze is `4f4f2772a84f63aabdbef0b32e09732aedd0cda3`; no semantic source, expectation or evaluator changed after it.

R completed **4/6** required main runs correctly and faithfully within the call/time bounds. S completed **1/2** lifecycle journeys. These are separate denominators. Valid matched pairs: **6/6**. Mean penalized cost B/R: **190.24 / 150.33 seconds**; measured benefit: **20.98%**. The combined reliability/benefit gate is **FAIL**.

| Pair | Scenario | Order | B cost, s | R cost, s | Both correct/complete | R/B charged-time ratio |
|---|---|---|---:|---:|---|---:|
| 0 | ordinary | BR | 175.64 | 67.97 | True | 0.39 |
| 1 | ordinary | RB | 128.17 | 66.57 | True | 0.52 |
| 2 | ordinary | BR | 117.66 | 72.22 | True | 0.61 |
| 3 | correction | RB | 240.00 | 215.22 | False | unavailable |
| 4 | correction | BR | 240.00 | 240.00 | False | unavailable |
| 5 | correction | RB | 240.00 | 240.00 | False | unavailable |

Each correct complete run contributes measured charged time; a valid failed/incomplete attempt contributes 240 seconds. Invalid or unexecuted comparisons remain unavailable and cannot create penalty credit. Ratios apply only to pairs where both completed correctly. Scenario means: `{"correction": {"B": 240, "R": 231.7414722032845}, "ordinary": {"B": 140.48794268320003, "R": 68.91873253447314}}`. Raw times, milestones, calls, page lengths, semantic/fidelity results and failures are in [main receipts](cycle-17-main-results.json). Startup, full warmup, waits, reconstruction and clean main exit are charged; teardown is separate. This is a fixed engineering comparison, not a population reliability or tail-latency estimate. The local deterministic transport does not measure live generative quality.

| Incomplete or failed main run | Recorded outcome |
|---|---|
| acceptance-pair-3-B | RuntimeError('Warmup incomplete'); 0 of 10 required core actions; 0 tool calls; native correctness: unavailable; delivered correctness: unavailable |
| acceptance-pair-4-B | RuntimeError('Warmup incomplete'); 0 of 10 required core actions; 0 tool calls; native correctness: unavailable; delivered correctness: unavailable |
| acceptance-pair-4-R | 9 of 10 required core actions; required final completion send not issued; 16 tool calls; 3 added readiness polls; recorded charged boundary 214.69 s; native correctness: True; delivered correctness: True |
| acceptance-pair-5-R | 9 of 10 required core actions; required final completion send not issued; 16 tool calls; 3 added readiness polls; recorded charged boundary 220.56 s; native correctness: True; delivered correctness: True |
| acceptance-pair-5-B | RuntimeError('Warmup incomplete'); 0 of 10 required core actions; 0 tool calls; native correctness: unavailable; delivered correctness: unavailable |
| acceptance-S-journey-concurrent | 24 tool calls; recorded charged boundary 113.62 s; 2 earlier prefixes delivered correctly; stale cursor rejected; final current delivery incomplete; native correctness: True; delivered correctness: False |

| S journey | Recorded charged boundary, s | Tool calls | Complete required delivery |
|---|---:|---:|---|
| journey-recovery | 134.97 | 21 | PASS |
| journey-concurrent | 113.62 | 24 | FAIL |

S passed **28/30 development prefixes** and **28/30 sealed-variant prefixes** under the new complete contract. Development's whole-event checks passed 30/30. The two failed prefixes in each cohort concern the long name list: each development prefix has fourteen missing and one spurious alternative; each sealed prefix has fifteen missing and one spurious alternative. Admission completeness and candidate dependency-version checks also fail. The fixed parser/reference rules do not recover the authored inventory. The synthetic native-policy test verifies the sixteen-candidate bound independently; it does not repair that extraction failure. The original expectations and all failed attempts are retained.

| Worker cohort | Complete new contract | Whole-event projection against new expectations | Prefixes missing required metadata |
|---|---:|---:|---:|
| R development | 0/30 | 14/30 | 30 |
| S development | 28/30 | 30/30 | 0 |
| R sealed variants | 0/30 | 14/30 | 30 |
| S sealed variants | 28/30 | 30/30 | 0 |

The whole-event projection excludes the new alternative/progress checks and includes the declared changes to original-source attribution and recovery. R's missing metadata cannot be interpreted as a known incorrect eligible set. Differences on the projection separately expose lifecycle and source-attribution behavior under the new expectations.

Both historical-profile R and contract-adapted S preserved 47/47 legacy prefixes across 36 scenarios in development. Isolated pinned-R2 verification: **47/47**. S's intended changes preserve the original source through clarification and restore ambiguity after clarification-only withdrawal; the old C16 zero-answer receipt is unchanged. Current source withdrawal never authorizes resurrection. Candidate metadata unavailable under R is reported separately from whole-event errors and its actual retained candidate list; no eligibility is copied from S or gold. See [worker receipts](cycle-17-worker-results.json).

The 48 development and 54 exposed regression sources preserve compatible head/argument/role/grouping outputs and global selection/identity controls, including exact comparison with the published selected baseline. These component safeguards do not measure alternative-set or recovery quality. The existing model/parser/encoder assets and 128 raw-score rows are unchanged; no fitting, ontology expansion or calibration was performed. [Components](cycle-17-components.json), [validation](cycle-17-validation.json).

The native lifecycle checks cover explicit pending observation, retirement of unsupported binding, preservation of same-message Support IDs and original source groups, lost-ack replay, original-source withdrawal defeating prepared recovery, history, restart/journal rebuild and PLN preservation/withdrawal. Final revision-check status: **PASS**. Final worker/offline exact-parity results: `{"R": true, "S": true}`, under only Delta transaction-hash and OPERATION_COST timing exclusions. Full fresh-checkout suite: **395 passed, 1 warning in 159.12s (0:02:39)** (supervisor status `COMPLETED`). The historical baseline suite passed 391 tests. The fresh checkout reuses installed assets and is not an independent installation.

B/R1/R2 long-workload diagnostics produced the same semantic hash, with 10,131/5,319/3,827 RPCs and 14,922/13,357/13,546 native evaluations. All retained 746 prepared operations and 1,506 journal writes. Smaller helper startup and fewer round trips are measured separately from native execution; nested durations are not summed. Prefetch lies outside the old prepare timer and may inherit its preceding operation label. The first tracing-overhead check was highly variable and does not establish negligible full-workload overhead. Any follow-up is separately labeled in [costs](cycle-17-costs.json).

The eight-block follow-up toggled both client and owner/server instrumentation under fixed load. Mean OFF/ON time: 0.21/0.22 seconds; observed change: 2.91%. Semantic output equality: True. This measures only the small query workload; it does not establish full-warmup overhead. Raw blocks and the plan saved before execution are retained.

Two failed main rehearsals remain visible: R1 reached the correct native correction but exhausted 240 seconds before delivery; S exhausted 24 calls after two delivered prefixes and stale-cursor rejection. Before freeze, R2 expanded the existing batch and the S journey narrowed earlier query scopes while retaining the complete final mixed-message scope. There were no further main rehearsals or acceptance retries. One development snapshot exceeded its aggregate diagnostic query bound; per-signature bounded reads repaired that harness before freeze. A profile-report serialization error is retained separately from successful asset checks. Final development/legacy receipts were reused under verified runtime hashes; six still-sealed variants per arm were then executed. [Reuse accounting](cycle-17-execution-reuse.json), [failure census](cycle-17-failure-census.json).

Maximum registered RSS: **2.130 GiB**; maximum new artifacts observed: **1.771 GiB**; minimum free disk: **398.3 GiB**; maximum retained sampling gap: **1.811 s**. Sampled CPU total: **7239.8 s**; accounting omits final/reaped tails and editing/reporting costs. Paid API/GPU spend is **$0**; local compute is not free. Absolute four/eight-hour windows were not reset. Cleanup receipts identify any remaining owned processes. [Resource ledger](cycle-17-resource-ledger.json).

Independent reviewed messages and sequences remain **zero**. Calibration, selective commitment and independent graph/query utility remain **BLOCKED_ANNOTATION**. The existing 300-dialogue packet and twenty-message/ten-sequence pilot, original labels and coordinator entry point are preserved. No reviewers were contacted. Authored prefixes, variants and repeated timings are engineering evidence, not independent natural-dialogue samples. [Handoff](cycle-17-annotation-handoff.md), [reproduction](cycle-17-reproduction.md).
