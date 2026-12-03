# Cycle 8 results

On the fresh FEWS population, 4/6 frozen treatments and 1/6 newly selected metric/map treatments pass the transfer-gain gate. 0/3 students pass the combined teacher-quality/recall/direct-cost gate. 3/4 primary BGE width policies pass the combined quality/retrieval-cost gate. H4 remains unavailable because independent lexical and scope annotation is missing.

All three passing BGE policies use the full 1,024 dimensions. Their cost-gate passes do not demonstrate adaptive resolution reduction: the timings compare different index/read paths at the same width. The 256-dimensional policy fails the combined gate.

All features remain opt-in. The cycle creates no ontology entries automatically and changes no production defaults. Earlier reports remain intact. Fresh test populations differ from earlier cycles; these numbers are not a longitudinal improvement estimate.

## Execution and evidence

The exact registry contains **1032 planned records**, **848 executed**, with final statuses {'COMPLETED': 848, 'UNAVAILABLE': 177, 'RESOURCE_BLOCKED': 5, 'DEFERRED': 1, 'UNAUTHORIZED': 1}. Final failed cells: 0; failed execution attempts: 4. These include controls, contract tests and administrative checks. Failed execution attempts are preserved separately from cells that later completed successfully.

The final lexical cohort has 1,399 mentions: 1,079 known, 240 controlled aliased unknown and 80 empty-alias inputs, spanning 1,028 expressions and 1,257 source proxies. It contains 76 ambiguous expressions, 157 multiword mentions and no independently labeled unresolved contexts. The 5,000/200/200/200 coverage targets were not met; exclusions and margins were not relaxed. Calibration/development contain only 124/123 mentions and two ambiguous expressions each. This small selection population limits confidence in generalization.

Re-DocRED contributes 256 final documents with 6,613 annotated mentions and 8,724 relations; MultiWOZ contributes 500 final dialogues, 3,701 user turns, 254 nonempty state corrections and 47 deletions. Their existing human annotations support relation/coreference and task-slot diagnostics, respectively. Neither supplies the complete lexical/scope gold required for H4. No new independent human review was commissioned for this cycle. Pretraining exposure is unknown.

The [leakage and annotation audit](cycle-8-leakage-annotation-audit.json) found no prohibited source/expression, exact/near context or auxiliary overlap. Source groups are normalized bibliographic proxies, not verified work identities. The [global selection](cycle-8-selection-lock.json), [calibration](cycle-8-calibration-lock.json) and [evidence locks](cycle-8-evidence-file-lock.json) were committed before releasing any final annotations.

## Transfer and metric learning

| Direction | Frozen ΔMRR [adjusted envelope] | Gain / native NI | Selected metric/map ΔMRR [adjusted envelope] | Gain / native NI |
|---|---|---|---|---|
| Qwen → BGE | 0.0240 [0.0130, 0.0350] | FAIL / FAIL | 0.0010 [-0.0031, 0.0050] | FAIL / FAIL |
| Qwen → Mixedbread | 0.0000 [0.0000, 0.0000] | FAIL / FAIL | -0.0012 [-0.0042, 0.0015] | FAIL / FAIL |
| BGE → Qwen | 0.0921 [0.0694, 0.1147] | PASS / FAIL | 0.0096 [-0.0084, 0.0283] | FAIL / FAIL |
| BGE → Mixedbread | 0.0620 [0.0334, 0.0900] | PASS / FAIL | -0.0369 [-0.0626, -0.0124] | FAIL / FAIL |
| Mixedbread → Qwen | 0.1080 [0.0850, 0.1314] | PASS / FAIL | 0.0648 [0.0454, 0.0867] | PASS / FAIL |
| Mixedbread → BGE | 0.0959 [0.0714, 0.1195] | PASS / FAIL | 0.0270 [0.0107, 0.0440] | FAIL / FAIL |

Target-native noninferiority passes 0/6 frozen and 0/6 newly selected treatments. Transfer gain requires at least .03 MRR and positive lower bounds under both document and expression grouping; native noninferiority uses −.05. Each six-direction family is adjusted separately. The table shows the envelope of the two adjusted intervals, and each point averages the three fixed seeds.

The sole passing new treatment is Mixedbread → Qwen with a learned map and fixed identity metric. This pass does not establish an independent metric-learning benefit. Development selected metric-only treatments for the two Qwen-source directions and map-only treatments for the other four directions; none of the new selected treatments establishes target-native noninferiority.

The 144 new metric cells distinguish fixed-map learned metrics, learned maps with identity metric, joint optimization, Householder controls and matched native controls. All use the same training-only labels/hard negatives and 60-step cap. The full PSD family is a bounded neighborhood of identity. Parameter counts, convergence, spectrum bounds, norm/score distributions, hubness, rank/condition diagnostics and map–metric interactions are in the [registry](cycle-8-metric-registry.json), [full final metrics](cycle-8-final-method-metrics.json), [numerical audit](cycle-8-numerical-checks.json) and [metric/distillation results](cycle-8-metric-distillation-results.json). Missing exact Qwen 50k seed populations remain 144 unavailable records.

![Transfer uncertainty](cycle-8-transfer-uncertainty.png)

## Complementary retrieval distillation

| Query encoder / selected student | Global MRR | Recall@20 | Teacher ΔMRR [adjusted envelope] | Direct total query saving | Combined H2 |
|---|---:|---:|---|---:|---|
| Qwen / residual-fullkl | 0.6529 | 0.9079 | -0.1573 [-0.1831, -0.1317] | 42.84% [41.6418%, 43.8577%] | FAIL |
| BGE / residual-supervised | 0.6539 | 0.9478 | -0.1564 [-0.1862, -0.1272] | 83.37% [83.0460%, 83.6577%] | FAIL |
| Mixedbread / ridge | 0.6084 | 0.8610 | -0.2018 [-0.2325, -0.1718] | 70.14% [69.8156%, 70.5192%] | FAIL |

The three-encoder teacher has MRR 0.8102. Its training-only standardized score fusion is a ranking target, not calibrated truth. The 81 student cells include analytical projections, full-inventory KL, sampled listwise, pairwise and supervised objectives. Sampled KL has no importance correction and is not full-inventory KL. One student query uses one native encoder and its adapter; teacher prototypes and any projection are prepared offline. Teacher queries are never invoked inside student inference.

Across 25 selected seed-0 method checks, 1 pass the global Recall@20 lower-bound gate and 23 pass the alias-assisted lexical Recall@10 lower-bound gate. These use the full known-query cohort, including unambiguous aliases; they do not establish calibrated grounding.

The latency experiment measures 32 fixed development queries, three randomized repetitions, new native forwards and exact retrieval, with all three encoders resident. Startup and offline index work are separate. Cost intervals bootstrap the same ratio of summed times as the point estimate; both savings and their intervals are percentages. These are warm shared-host measurements. H2 additionally requires Recall@20 lower bound .95, both teacher-MRR lower bounds −.05 and direct savings/lower bounds at least 25%. A native improvement alone does not pass H2.

The [detailed results](cycle-8-metric-distillation-results.json) retain matched supervised native comparisons, two-native controls, teacher top-20 overlap, complementary rescues and held-out positive-query concept/expression strata. Prototype/negative exposure is reported separately: unseen positive query concepts do not imply unseen definitions. The [encoder router](cycle-8-encoder-router-results.json) chooses before one query encoder using contextual metadata and a development nominal budget. Its measured actual budget and one-percent parity checks are reported separately; nominal equality is not claimed as actual equality.

![Student quality and cost](cycle-8-student-quality-cost.png)

## Adaptive width and index performance

| Primary BGE policy | Mean width | ΔMRR [adjusted envelope] | Δmacro [adjusted envelope] | Measured retrieval/transform saving | Modeled encoder-inclusive saving | H3 |
|---|---:|---|---|---:|---:|---|
| conditional | 1024.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 27.36% | 2.52% | PASS |
| fixed-256 | 256.00 | -0.0084 [-0.0220, 0.0053] | 0.0208 [-0.0431, 0.0833] | 75.85% | 6.97% | FAIL |
| global | 1024.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 28.90% | 2.68% | PASS |
| random | 1024.00 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 29.40% | 2.74% | PASS |

Both quality lower bounds must exceed −.01 and measured retrieval/transform savings and their lower bounds must reach 25%. Full encoder cost is always charged; no early exit saving is claimed. Encoder-inclusive values sum separately measured components and are not direct single-query latency. The primary comparison uses the frozen Cycle 7 BGE PSD geometry and an optimized unrotated full-native reference. Router decision/transform/read work is charged cumulatively. Fixed/global/random actual cost parity is explicitly checked.

The conditional, global and random policies all retain 1,024 dimensions and reproduce native quality. Their 27–29% observed retrieval/transform savings compare cumulative chunked index reads with a single contiguous native-index read. This experiment does not isolate the cause of that timing difference or establish savings from lower resolution. A matched full-width chunked-native control is needed before attributing these passes to adaptive width. This interpretation leaves the locked numerical gate outcomes unchanged.

The [resident benchmark](cycle-8-resident-index-benchmarks.json) completed 180 cells across real inventories of 5,899, 13,151 and 27,025 concepts, resident/file-backed storage, batch 1/16, five widths and three seeds. It reports first-read and warm p50/p95/p99, throughput, index/build bytes and sampled RSS. Batch-16 latency is elapsed batch cost divided by 16, not request-level waiting latency. There is no OS cache eviction or physical DRAM-traffic claim. The [width report](cycle-8-width-results.json) includes a separate 65-comparison prefix family; 30 unsupported BGE/Mixedbread MRL cells remain unavailable. The [pre-final power plan](cycle-8-power-plan.json) is a simulation under declared assumptions, not proof of achieved power.

![Width quality and cost](cycle-8-width-quality-cost.png)

## Constrained observations and relational inference

| Final Re-DocRED arm | Valid outputs | Occurrence coverage | Relation precision | Recall | F1 | Total observed seconds |
|---|---:|---:|---:|---:|---:|---:|
| conservative | 256/256 | 0.3399 | 0.0000 | 0.0000 | 0.0000 | 0.04 |
| parser | 256/256 | 0.3399 | 0.4444 | 0.0009 | 0.0018 | 6.25 |
| coref | 256/256 | 0.3399 | 0.0000 | 0.0000 | 0.0000 | 37.34 |
| unconstrained | 0/256 | 0.3399 | 0.0000 | 0.0000 | 0.0000 | 4762.85 |
| constrained | 255/256 | 0.3399 | 0.0109 | 0.0025 | 0.0041 | 2306.92 |
| gold | 256/256 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 |

Finite classification enumerates only fixed source occurrence IDs and eight training-selected Wikidata predicates plus NONE. It is an actual finite output constraint; the unconstrained generation control uses post-hoc validation. Automatic occurrence/pair caps are 16/8 and source-derived, never gold-derived. Over-limit or malformed inputs abstain without truncation/repair. Scope fields stay UNKNOWN and proposals are not asserted world facts. Structural validity is distinct from semantic accuracy; absent annotation is not proof of a false world claim. The coreference arm emits links only, and the gold arm is an oracle.

NONE labels mean no registered predicate for the capped pair; the fixed scorer's broader no-supported-relation hypothesis can mismatch unregistered relations. This limitation was documented before final labels, without changing the scorer mid-run. Rejected occurrence/predicate/scope packets and unindexed coreference spans are counted separately. Auxiliary duplicate checks cover whole documents/dialogues; common short turns may recur.

The 24 graph/PLN records are completed relation-classification diagnostics. Full H4 status is **UNAVAILABLE_ANNOTATION**. Inverse-pair components have two variables and 81 exact assignments; they do not establish broad natural lexical graph quality. Supported-edge admission requires 200 independently informative documents. Per-cell admission, edge counts, exact/BP errors, proper scores and document-bootstrap known-relation macro differences are in the [graph/PLN report](cycle-8-graph-pln-results.json). Neutral missing factors remain neutral, and zero selected weight is allowed.

Development selected factor weight zero for both automatic and gold observations. Every final diagnostic therefore has zero nonneutral factors and fails informative-cohort admission. No natural propagation utility test is established by these executed diagnostics.

Actual pinned PLN deduction consumes bounded pairwise support, with strength and confidence separately calibrated before candidate normalization. It is not a full joint PLN graph solver. Automatic and oracle observations are separate; calibration uses calibration data and factor weights use development. Failed inputs count as errors with explicit proper-score penalties. Authored cycles, repeated/independent/conflicting support, withdrawal and retained-state/rebuild checks are mechanics diagnostics, not independent natural semantic gold.

![Extraction validity and quality](cycle-8-extraction-validity-quality.png)

## Calibration and episodic evidence

Across 100 method/calibrator combinations, **0 pass unknown detection** and **0 pass grounding**. Zero accepted outputs cannot pass. Controlled hash-withheld senses are missing-inventory unknowns, not unresolved ambiguity or natural prevalence. All selected methods preserve multi-gold probability mass. [Calibration results](cycle-8-calibration-results.json) include NLL, Brier, reliability, ECE, risk–coverage, aliased AUROC/AUPRC, accepted unknowns and frozen-threshold prior-shift reweighting. The disagreement calibrator incurs extra encoders and is not included in the one-encoder H2 cost claim.

| Dialogue correction comparison | Δaccuracy | Adjusted interval | Gate |
|---|---:|---|---|
| conservative/incremental versus conservative/snapshot | -0.1339 | [-0.1897, -0.0854] | FAIL |
| parser/incremental versus parser/snapshot | -0.1024 | [-0.1611, -0.0444] | FAIL |
| parser/hybrid versus parser/snapshot | -0.0906 | [-0.1458, -0.0396] | FAIL |

All 254 nonempty correction events are scored; disjoint replacements and overlapping acceptable-value changes are descriptive subgroups. The full 500-dialogue cohort is evaluated, with actual incremental ledger mechanics on a fixed 64-dialogue subset and equivalent state replay elsewhere. Oracle noncategorical spans are not delivery of the full gold state. Deletions and right-censored recovery are separate in the [dialogue metrics](cycle-8-dialogue-metrics.json).

| Conditional episodic policy versus | Quality difference | Actual cost ratio | Risk-increase upper bound | Combined quality/cost gate |
|---|---:|---:|---:|---|
| always-episodic | -0.0068 | 2.7563 | 0.0325 | FAIL |
| fixed | 0.0279 | 3.0580 | 0.0323 | FAIL |
| random | 0.0279 | 3.0649 | 0.0325 | FAIL |

The episodic experiment dispatches versioned SQLite task-slot snapshots using only current/past turns. Conditional prediction is timed; contextual features are precomputed for every policy, and original extraction/offline snapshot construction are separate. Fixed/random controls use the frozen development action fraction, with actual one-percent cost parity reported. This does not claim an implemented unified neural anytime controller, real clarification responses, or independent lexical/scope correction. [Active results](cycle-8-active-results.json) retain all six policies and denominators.

## Persistence, numerical checks and validation

The opt-in backend-neutral memory separates stable symbolic identity from versioned metadata, immutable native vectors, replaceable derived views and untrusted hypotheses. The SQLite backend uses atomic compare-and-swap updates and replayable events. Tests cover upgrades/stale transforms, rollback, concurrent reads/writes, missing views and restart. The [demonstration](cycle-8-multi-view-contracts.json) explicitly imports 32 existing dictionary IDs, stores 96 native and 32 derived views, and preserves IDs across restart and native/transferred retrieval without claiming geometric equivalence.

The final source checkout passes **224 tests** in 88.28s at `f66c7ad8e9d854a98c72536dffb81165602da344`. Nine selected metric fits, three selected students and twelve frozen baseline fits reproduce exactly; all three corpus reconstructions match their hashes. Reused weights, dependencies, source archives and training vectors are explicit. Fresh cache-disabled forwards and actual worker/channel integration are separate checks in the [validation receipt](cycle-8-validation.json).

FP64 is the primary scoring reference. All 25 strict FP32 full-ranking checks fail, despite identical top decisions and maximum posterior difference below 5.1e-8. Existing tolerances are unchanged; these diagnostic failures are not concealed by decision agreement. The original channel response remains unchanged and semantic context remains untrusted. Actual cancellation, restart, replay, withdrawal and pinned PLN checks are documented, with their tested revisions and scopes.

## Resources and limitations

Peak sampled aggregate RSS was 9.39 GiB and peak new artifacts 7.15 GiB. Minimum observed free space was 55.41 GiB. Recorded maximum sample gap was 1.172s. API and paid GPU spend were $0; local CPU cost was unmetered. The [resource report](cycle-8-resource-report.json) gives absolute windows, every receipt, reused dependency versions and observed limits.

One outer pilot supervisor terminated with exit 143; its cause is unknown. The child stopped on a stale lease. The unobserved gap is not claimed as continuously verified resource compliance. The failed attempt and partial outputs remain, as do the failed initial width-selection path and orchestration error; explicit retries are distinguished from research failures in the [failure census](cycle-8-failure-census.json).

Final relation evaluation encountered an output-serialization failure after twelve diagnostic cells: a NumPy boolean adequacy flag could not be written to JSON. Its retry completed all 24 graph diagnostics, then extraction reporting stopped when a successful record's null error was treated as text. Both failed receipts and logs are preserved, along with the first partial report. Repairs change only report output handling; validated PLN caches and all locked evidence, selections and gates remain unchanged. A separate attempt resumes only the extraction summary. The final fresh-checkout suite includes regressions for both report boundaries.

Independent 4096D fitting did not run. The complete prior 1k forecast is 30,332.98 seconds; the separate 14-hour CPU proposal includes a safety factor and reserve. The Qwen BF16 padding failure remains failed at the original .001 tolerance. Atomic shard/resume tests use small arrays and do not count as a 4096D fit. Larger widths are deferred and paid compute unauthorized. See the [high-width plan](cycle-8-highwidth-admission-resume.json).

## Next decision

Keep experimental defaults disabled and prioritize a larger independently annotated, source-disjoint calibration/context cohort before more ontology-discovery features. Use the transfer, student and width gates to choose narrowly targeted follow-up experiments rather than treating point gains or schema validity as grounding. The relation arm needs independently labeled lexical links and scope; the calibration arm needs substantially more ambiguous development/calibration examples. Authorize a separate high-width tier only after the padding contract and complete-run forecast are resolved.

Reproduction commands, exact source identities and publication checks are in the [reproduction guide](cycle-8-reproduction.md). The [package matrix](cycle-8-package-matrix.md) and [artifact manifest](cycle-8-artifact-manifest.json) provide the complete accounting.
