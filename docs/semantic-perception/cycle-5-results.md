# Cycle 5 results

Qwen's context-complete readout improves fresh sense discrimination, but none of the three selected policies meets the calibrated-grounding targets. Automatic natural-dialogue corrections match the snapshot baseline, and transfer remains directional. All experimental defaults remain off. Controlled visibility, semantic discrimination, calibrated commitments and engineering correctness are separate gates; a positive result in one does not authorize autonomous grounding.

Models: **0** Qwen3-Embedding-0.6B, **1** BGE-M3, **2** mxbai-embed-large-v1. The frozen baseline is `84d73bacec7b3dff5584234b49eefdfb165ae321`. The [protocol](cycle-5-protocol.md), [selection lock](cycle-5-selection-lock.json), [calibration lock](cycle-5-calibration-lock.json), [numeric results](cycle-5-numeric-results.json), and [cell census](cycle-5-cell-registry.json) are the authoritative records.

## Fresh semantic results

| Model | Selected view | Old macro | Selected macro | Sense gate | Experience gate |
|---|---|---:|---:|---|---|
| 0 | final-token | 0.1952 | 0.3382 | PASS | FAIL |
| 1 | native-layer12-first | 0.2813 | 0.2907 | FAIL | FAIL |
| 2 | native | 0.3648 | 0.3648 | FAIL | FAIL |

![Fresh native sense discrimination](cycle-5-native.svg)

Macro accuracy averages observations within known senses, senses within ambiguous expressions, then expressions. Any acceptable gold sense counts as correct. Gates use 2,000 paired document and expression bootstrap replicates and the preregistered Bonferroni families. Both adjusted lower bounds must pass. Mixedbread selected its unchanged native view, so its new-versus-old comparison is an exact zero control, not an improvement. BGE's native layer search was an adaptive development extension after all initial views failed the controlled target-switch test.

For Qwen, the old inventory had 21,804 near-identical same-head pairs among 22,263 audited pairs; the selected readout has 0 at the fixed cosine threshold of 0.999999. This supports the context-visibility diagnosis, while the separate calibration gates determine whether the resulting evidence supports commitments.

The holdout contains **5,000 MASC mentions**, including **3,381 known** and **822 aliased unknown** observations. It has only **27 ambiguous expressions**, **0 multiword mentions**, and **0 genuinely unresolved contexts**: the corresponding coverage targets or subgroup claims remain unmet. Source grouping uses original document parent directories, not proven independent authors or domains. WordNet 3.1 annotations are mapped by exact lemma key to the frozen 3.0 inventory; unresolvable mappings and conflicting source identities were excluded before selection. [Coverage and exclusions](cycle-5-corpus.json), [leakage audit](cycle-5-leakage-audit.json).

## Cross-model transfer and experience

Completed **74/90 primary 1024D maps**, **134 total full-width fits** including controls/factorials, and **8 compression fits**. Training sizes and seeds are reported separately; missing 50k cells never inherit a smaller cell's result. Source-only transfer encodes zero target queries; the target-native oracle is a separate arm.

All six 50k seed-0 primary comparisons and their 36 map controls completed. Three seeds completed through 10k for all directions; BGE–Mixedbread also completed all three seeds at 25k and 50k. The 16 missing primary cells are Qwen-related directions at 25k/50k for seeds 1/2. Remaining Qwen extraction stopped before the unchanged deadline because the fixed-order completion forecast exceeded the remaining budget even at the fastest observed saved-batch speed. This resource decision used input order and timings only; partial caches were retained. [Forecast and stop receipt](cycle-5-primary-stop-forecast.json), [final fit pass](cycle-5-final-fit.json), [scoring refresh](cycle-5-final-scoring-refresh.json).

| Direction | 50k source-only MRR | Target-native MRR | Paired difference | Gate |
|---|---:|---:|---:|---|
| 0 → 1 | 0.2230 | 0.4451 | -0.2221 | FAIL |
| 0 → 2 | 0.1987 | 0.3136 | -0.1148 | FAIL |
| 1 → 0 | 0.0898 | 0.1795 | -0.0897 | FAIL |
| 1 → 2 | 0.4777 | 0.3136 | 0.1641 | PASS |
| 2 → 0 | 0.0050 | 0.1795 | -0.1745 | FAIL |
| 2 → 1 | 0.2361 | 0.4451 | -0.2090 | FAIL |

![Transfer learning curves across completed exact sizes and seeds](cycle-5-transfer.svg)

Full metrics, geometry, rank/conditioning, uncertainty and exact fit checksums are in the [fit registry](cycle-5-fit-registry.json) and [transfer results](cycle-5-transfer-results.json). [Paired factorial effects](cycle-5-factorial-results.json) hold inputs and 5k training pairs fixed while changing source or target-definition view. They do not isolate all contributions of normalization, map conditioning or retrieval scoring. No causal width attribution is made across checkpoints.

At the fixed 5k diagnostic size, changing Qwen's source to its readout changed MRR by -0.2246 toward BGE and -0.1972 toward Mixedbread with each selected target inventory held fixed. Changing Qwen's target inventory with the selected source held fixed changed incoming MRR by +0.0513 from BGE and +0.0029 from Mixedbread. The nominal document and expression intervals are recorded for every effect. This exploratory factorial separates source and inventory interventions; native sense improvement does not establish transferable geometry.


Experiential inventories use fixed concepts and the first 5k training observations with 1/5/10/25 labels per supported sense. Unsupported concepts retain their definitions. The primary comparison is against the best development-selected control with the **same label budget**, including frequency/prior and ridge classifier controls. Definition-only comparisons have less supervision and are explicitly secondary. [Prototype audit](cycle-5-prototype-audit.json), [transferred experience](cycle-5-experiential-transfer-results.json).

Residual/displacement diagnostics reuse authored development interventions with matched occurrence carriers. They are exploratory, not fresh confirmation. Differences travel through the linear map only; the affine displacement reconstruction is checked numerically. Fresh WSD neutral extraction remains deferred under the fixed compute budget. Independent two-hop maps compose both matrices and offsets; routing remains disabled. [Controls](cycle-5-control-results.json), [residual diagnostic](cycle-5-residual-results.json).

## Calibration and unknowns

| Model | Aliased recall | Aliased precision | Known coverage | Selective error | Unknown / grounding gates |
|---|---:|---:|---:|---:|---|
| 0 | 0.0304 | 0.8621 | 0.0000 | — | FAIL / FAIL |
| 1 | 0.0182 | 0.7500 | 0.0000 | — | FAIL / FAIL |
| 2 | 0.0000 | — | 0.0000 | — | FAIL / FAIL |

These are point estimates; gate decisions also require conservative document/expression interval bounds, with an IID Wilson reference preventing a zero-error bootstrap from certifying zero risk. A missing precision or accepted-risk subgroup is inconclusive, and zero coverage never passes grounding. Empty-alias detection is reported separately from semantic aliased-unknown detection. Probability fits use calibration only, thresholds use development only, and no prior-shift correction is assumed. Multi-gold NLL uses total acceptable mass; Brier uses uniform mass over acceptable labels. [Calibration audit](cycle-5-calibration-audit.json).

## Natural evidence accumulation and actual integration

On **200 natural MultiWOZ dialogues**, the evaluator treated **112 nonempty changes in annotated slot state** as correction events. Automatic packets corrected **58/112**, exactly matching full-prefix snapshot reconstruction. The paired improvement is **0**, with nominal and adjusted intervals **[0, 0]**: **FAIL**. The gold packet oracle corrected 112/112 and has annotation access unavailable to the automatic method. All matched automatic/snapshot/hybrid arms use zero neural encoders; the hybrid is the same conservative fallback. This is task-state tracking, not unrestricted word-sense grounding.

Replay and **424 mid-dialogue restarts** produced zero posterior drift. Of 112 changes, 58 were corrected immediately, one a user turn later, and 53 remained censored. Exact automatic span precision against available source annotations was 0.1044 and recall 0.5818; categorical mentions are incompletely covered by those gold spans, so this is not exhaustive extraction precision. Coreference recovered 0/44 source `copy_from` links (7 predictions); correction links recovered 37/112 derived state-change links. Natural negation/modality/scope and second-human agreement were unavailable. Timing and link analyses added after the initial natural run are marked reporting extensions; the locked parser and primary result were unchanged. [Natural report](cycle-5-natural-dialogue-results.json).

Actual PeTTa/PLN retained-state inference passed 32 withdrawal/re-inference cycles against fresh truth-value rebuilds. The real persistent worker plus command bridge passed 16 authored updates and four restarts with zero posterior drift. Authoritative snapshots retire absent owned support and invalidate dependent conclusions. Strength/confidence remain separate from normalized candidate posteriors. Conversion calibration is an authored Bernoulli diagnostic, **not natural-language truth calibration**. The source-only neural worker and actual channel subprocess also ran; published hypotheses remain untrusted data and original message delivery is preserved. A matched natural-data quality comparison of no reasoning, relational compatibility and PLN with automatic versus gold annotations remains unexecuted. No hosted LLM loop ran. [PLN](cycle-5-pln.json), [PLN worker](cycle-5-pln-worker-results.json), [channel/encoder worker](cycle-5-worker.json).

## Engineering and limits

At 16,384 packets, indexed in-memory updates had p50 **0.000538 s**, versus **11.144 s** for the full-copy reference in the matched 16-update benchmark, with zero drift. Full-history persistence remains linear. A packet-only SQLite journal bounds replay to 255 events after a successful checkpoint, but its largest measured update including checkpoint took **5.838 s** and restart **4.222 s**. It is an opt-in adapter; the worker's existing full-snapshot persistence remains unchanged. Dependency fanout and retained history prevent an O(1) claim. [Ledger](cycle-5-ledger-performance.json), [journal](cycle-5-journal-performance.json).

![Matched in-memory ledger update timings](cycle-5-ledger.svg)

FP32 application preserved development rankings and decisions but exceeded the locked posterior-error tolerance (maximum correctness-probability error 1.357e-6 versus 1e-6). FP64 remains the reference. Inference, exact occurrence caching, IPC, matrix batches and retrieval have separate measurements; cold-object timings do not clear the OS file cache. [Numerical performance](cycle-5-numerical-performance.json), [latency model 0](cycle-5-latency-0.json), [model 1](cycle-5-latency-1.json), [model 2](cycle-5-latency-2.json).

The 2560D final-token and marked-context views failed target-switch eligibility. The 4096D final-token view passed the controlled screen (23/40 target switches) in about 41 minutes. Its marked-context attempt was stopped when the measured completion forecast exceeded the remaining unchanged tier. The 5k paired pilot was projected far beyond that budget, so full-size high-width maps and trained-output MRL comparisons remain blocked. See the [visibility audit](cycle-5-context-visibility-audit.json) and [forecast/stop receipt](cycle-5-highwidth-stop-forecast.json). Frozen 768D models are retained prior regression evidence only. Additional E5/Jina/Voyage local candidates were deferred; commercial adapters remained unauthorized.

Sampled peak aggregate RSS: **40.08 GiB**; peak new artifacts **19.76 GiB**; minimum free disk **101.88 GiB**. API spend **$0**. CPU, storage and bandwidth costs are unmetered. The [resource report](cycle-5-resources.json) records the unchanged deadlines, sampled scope and every enforced stop. [Fresh tests](cycle-5-fresh-tests.json) and [cached reproduction](cycle-5-fresh-reproduction.json) reuse installed dependencies and verified vectors, not independent full re-encoding.

A temporary shard rename interrupted resource sampling for about 34.1 minutes. The per-batch absolute inference deadline remained active, but peak resource use during that gap is unknown. The [preserved failure and recovery](cycle-5-resource-monitor-repair.json) records current measurements at restart and the bounded-retry, fail-closed repair. Sampled resource limits are not a claim of continuous measurement.

The next decision must follow calibrated evidence quality and natural correction gains. No result here enables automatic ontology promotion, reliability routing or autonomous grounding. The [package matrix](cycle-5-package-matrix.md) lists incomplete work and the [reproduction guide](cycle-5-reproduction.md) records lawful inputs and commands.
