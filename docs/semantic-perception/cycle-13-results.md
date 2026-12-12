# Cycle 13 results

Cycle 13 adds opt-in native typed selection, bounded role assignment, reversible selected-mention identity and resumable relation neighborhoods to the actual Iter loop. The frozen implementation and selection commit is `cfe32f08e416c0a25f2dcbb25f991e5605c3c864`. Production defaults, identity unions and ontology promotion remain disabled.

Fresh final component evaluation contains **36 Re-DocRED source groups and 96 UP source groups**. Strict exclusions prevented reaching the 96-document Re-DocRED final target and the 256-group UP training target (162 available). No exclusions were relaxed. There are still **0/200 independently reviewed contextual messages and 0/100 sequences**; independent full-graph, calibration, QA and scheduling utility are blocked.

## Final component outcomes

| Metric | Matched frozen/control baseline | Locked Cycle 13 arm |
|---|---:|---:|
| Mention precision | 16.83% | 38.35% |
| Mention recall | 87.47% | 84.92% |
| Mention F1 | 27.97% | 52.00% |
| Composition argument F1 | 44.31% | 44.23% |
| Composition role F1 | 37.74% | 37.69% |
| Composition grouping F1 | 16.80% | 16.80% |
| Identity macro pair F1 | 19.21% | 34.99% |
| Identity micro precision | 11.95% | 36.43% |
| Relation candidate recall | 21.45% | 48.16% |
| Relation macro F1 | 2.02% | 5.87% |

Mention metrics compare selected occurrences with the same high-recall native registration universe. All registrations remain available after suppression. Composition uses the strongest development-locked C11/C12 baseline, with the separate fixed syntax role policy. Identity includes every predicted pair, unmatched endpoints and misses. Relation F1 is annotation-relative; missing annotations are unverified, not certified negatives. Gold endpoint/predicate interventions are reported separately in machine-readable metrics and are not automatic results.

The selected mention model is contextual seed 0, greedy budget 64, factor 0.25. Identity selects lexical ranking over selected mentions at bound 16. The selected relation plan is global at cap 256 with the unchanged 398-feature linear classifier fitted to the same fresh training positives. Fair lazy expansion remains a separate comparison. Joint role assignment did not exceed the independent selected-span arm on development; a mechanics result does not establish a benefit from joint factors.

## Locked gates

Paired source-group bootstrap uses 10,000 resamples, seed 13 and the preregistered 12-endpoint family. Gains require the point threshold and adjusted lower bound above zero; noninferiority requires the lower bound above the negative margin. Exact intervals and denominators are in [the gate report](cycle-13-gates.json).

| Gate | Result |
|---|---|
| registration recall | PASS |
| selected mentions | PASS |
| argument registration | PASS |
| composition | FAIL |
| identity | PASS |
| relation candidate | PASS |
| relation f1 | FAIL |
| late chunking | PASS |
| native mechanics | FAIL |
| selective identity | BLOCKED_ANNOTATION |
| full contextual graph | BLOCKED_ANNOTATION |
| independent qa | BLOCKED_ANNOTATION |
| independent anytime | BLOCKED_ANNOTATION |

Gate totals: **6 passed, 3 failed, 4 blocked by annotations**. Registration comparisons have exact zero differences because the frozen registration implementation and native admitted universe are preserved; selection and argument activation are separate stages.

The full equal-supervision solver grid is development evidence; the final selection contrast alone does not isolate the causal contribution of pair factors from the learned ranker.

At cap 256, the selected and baseline plans emit 9,216 and 9,216 candidate pairs. Summed bounded search takes 15.266s versus 9.914s. These timings include the full shared-prefix search charged to each cap and are **not production scheduling latency or proof of cost parity**. Per-anchor native work and its queue/counter guards are exercised independently, including equality with bounded candidate sets.

## Native execution and verification

The frozen baseline passed 330 tests; the final fresh detached checkout passed **346 tests**. Exact native journal restart and fresh semantic rebuild pass, excluding only Delta transaction hashes and OPERATION_COST timing telemetry. The exact rebuild fixtures are authored symbolic scenarios; neural view reuse and fresh inference are verified separately. Active/passive and verbal paraphrase matched their authored normalized graphs, while nominalization did not; the five reversal/scope contrasts remained distinct. Actual `iter.metta !(main)` completed its scripted transport scenario with native tools, contextual injection, source text preserved and exact restart. The first fresh frozen main-loop run failed two ordinary five-second tool deadlines under concurrent workload, leaving no claims for its scripted PLN step. The unchanged frozen harness and the cache-compatible runtime passed separately in isolation. That failure remains in the overall native gate; the deadline was not increased. Scripted responses establish control flow, not live model quality. Cancellation, stale source/context/selection tickets, concurrent replay, counter races, source isolation, reactivation and retired-support protection have native fixtures.

Fresh corpus reconstruction matches all locked hashes. Selected numerical refits and cache-disabled inference have maximum raw drift **9.25e-14**. The published cache-compatible implementation passed **347 tests** in its own detached checkout. The environment and local assets were reused; this is not an independent installation. The detailed receipts are in [validation](cycle-13-validation.json).

Late Chunking uses **25 contextual forwards versus 3198 isolated and 410 batched forwards** across 24 final sources. A fixed contextual-trained scorer correctly classified 195 versus 115 of 470 annotated positive gold-endpoint pairs. The paired source-level quality contrast is 17.57 percentage points with adjusted interval [5.50, 31.60]. This is separate from automatic graph quality. Isolated representations were not retrained.

There are 36 randomized scheduling trials (three repeats for six policies in warm and parser-cold conditions), with 1540 observed FIFO/task comparisons within 5% elapsed cost. Parser-cold does not mean an OS-cold or fresh-import environment. Authored first useful answers and curves remain mechanics evidence; independent anytime utility is blocked.

## Resources, failures and limits

The locked resource windows were never reset. The maximum registered aggregate RSS was 7.22 GiB; the maximum monitoring gap was 1.379s. Private Cycle 13 artifacts occupied 3.79 GiB at reporting. Paid API and GPU spend is $0. Overlapping job sums are not elapsed makespan, and local unmetered edits/metadata/publication work is disclosed in [resources](cycle-13-resources.json).

The [failure census](cycle-13-failure-census.json) retains initial implementation/harness failures and interrupted development sweeps, including their costs and partial outputs. No final semantic retuning was performed. A [post-freeze cache compatibility repair](cycle-13-post-freeze-compatibility.json), commit `58ac527803e23a166272e42fa19a01fd4f64bd90`, enforces the existing 4,096-vector limit even for repeated selection-only calls and protects current-source pools. Its native selections/raw scores match isolated processing in a regression test. Models, features, thresholds, budgets and selection lock are unchanged. Final component estimates remain attributed to the frozen implementation; the repair has separate full-suite, native and fresh-inference verification. Two pre-existing unused-import lint findings outside the changed files remain; changed-file lint and diff checks pass.

Logical working-set eviction and reactivation preserve stable IDs and history. Growth was measured through 16,384 occurrences; append-only history continues to grow. Synthetic vector-allocation comparisons are not inference benchmarks. Safe archival is explicitly deferred, with no destructive deletion or permanent promotion.

## Research decision

Keep the cycle opt-in. The useful next work is to test the precision/coverage boundary on a larger independent cohort, inspect suppressed mentions and unresolved identity decisions, and obtain independently reviewed contextual/nonlink/scope/task labels. Diagnose argument and predicate errors before adding ontology-discovery features. The current component improvements cannot substitute for calibrated commitments or verified contextual understanding. Relation predicate/existence quality remains weak despite wider candidate coverage, and main-loop deadline reliability needs attention before expanding features. [Error analysis](cycle-13-error-analysis.json) separates suppression, role interventions and predicate oracles; [risk/coverage diagnostics](cycle-13-identity-risk-coverage.json) are explicitly uncalibrated.

## Figures and artifacts

![Mention precision and coverage](figures/cycle-13/coverage-precision.png)
![Composition](figures/cycle-13/composition.png)
![Identity](figures/cycle-13/identity.png)
![Candidate recall and search cost](figures/cycle-13/candidate-recall-cost.png)
![Authored anytime curves](figures/cycle-13/anytime.png)
![Storage growth](figures/cycle-13/storage-growth.png)

[Protocol](cycle-13-protocol.md) · [Architecture audit](cycle-13-architecture-audit.md) · [Atom contract](cycle-13-atom-contract.md) · [Selection lock](cycle-13-selection.json) · [Calibration lock](cycle-13-calibration-lock.json) · [Package matrix](cycle-13-package-matrix.md) · [Reproduction](cycle-13-reproduction.md) · [Cell registry](cycle-13-cell-registry.json) · [Neural ledger](cycle-13-neural-ledger.json) · [Artifact manifest](cycle-13-artifact-manifest.json)
