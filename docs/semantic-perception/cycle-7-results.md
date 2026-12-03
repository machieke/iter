# Cycle 7 results: spectral alignment and contextual evidence

Cycle 7 finds useful but limited alignment gains. Four of six conditioned transfer directions pass the preregistered improvement gate against their strongest development-selected unconditioned map; none passes noninferiority to its target-native encoder. Three-native fusion passes global Recall@20, while every primary method fails unknown detection and calibrated grounding. These results support continued work on contextual evidence and calibration before ontology discovery or autonomous grounding.

This is a fresh evaluation after committed selection and calibration locks. The frozen baseline is `fd586540db4ab8368505c69cf7ac09ecb18fe09d`; global locks were committed at `9bd50e106163277a86c746fa875977d5284f3dab` on 2026-12-03 at 09:07:57 UTC, before final annotations were released at 09:09:50 UTC. No final-dependent selection was performed. Earlier cycles and production defaults remain unchanged.

See the [protocol](cycle-7-protocol.md), [pre-final implementation decisions](cycle-7-implementation-decisions.md), [package matrix](cycle-7-package-matrix.md), [reproduction commands](cycle-7-reproduction.md), [publication audit](cycle-7-publication-audit.json), and [artifact manifest](cycle-7-artifact-manifest.json). Machine-readable reports retain denominators, both grouping intervals, seed-level scores, identities, costs and failed attempts.

## Population and interpretation

The new FEWS final population contains **3,871 mentions**: 2,985 known senses, 668 aliased unknowns and 218 empty aliases; 2,437 expressions, 3,364 document proxies, 272 ambiguous expressions and 479 multiword mentions. The inventory is fixed at 13,151 concepts. Sense-balanced macro accuracy has support from 917 known observations across 591 senses and 272 ambiguous expressions. Training/calibration/development contain 657/375/348 mentions.

Strict prior-source, expression and context exclusions leave a **1,129-mention shortfall** against the 5,000 target. There are **zero independently annotated unresolved contexts**, a shortfall of 200. Hash-withheld senses are controlled unknowns, not unresolved-context gold. FEWS author/title groups are proxies, and pretraining overlap is unknown. The [leakage audit](cycle-7-leakage-audit.json) passes exact/near-context and group checks; the [corpus report](cycle-7-corpus.json) records acquisition, exclusions and checksums. Cycle 6 scores describe a different population and cannot establish a longitudinal improvement here.

The fresh SGD final population has **2,000 dialogues**, 20,064 user turns, 3,944 annotated corrections and 8,225 annotated spans. Previous Cycle 6 final dialogues and whole contexts were excluded. Slot gold supports task-binding and correction diagnostics; it is not exhaustive semantic, coreference, role or scope annotation. The learned-observation cohort is fixed at 64 calibration, 64 development and 128 final user turns. See [SGD corpus](cycle-7-sgd-corpus.json).

Every admitted native cache completed 18,402 records, and each candidate scorer completed 19,278 pairs, with no failed inputs. Final statistics use 2,000 paired bootstrap replicates, seed 7, with separate document/expression grouping for WSD and dialogue grouping for corrections. Multiplicity and conservative rare-event Wilson bounds were fixed before release: six transfer directions, four width/candidate/global-recall comparisons, and all 12 primary methods. Zero coverage cannot pass a grounding gate.

## Lexical discrimination, global retrieval and grounding

| Method | Sense macro | Lexical Recall@10 | Global MRR | Global Recall@20 |
|---|---:|---:|---:|---:|
| Lexical control | 0.3833 | 0.9836 | — | — |
| Frequency control | 0.3443 | 0.9829 | — | — |
| Qwen 0.6B native | 0.5708 | 0.9960 | 0.5983 | 0.8637 |
| BGE native target-token view | 0.4028 | 0.9859 | 0.6309 | 0.9400 |
| Mixedbread native target-token view | **0.6419** | 0.9970 | 0.6283 | 0.8459 |
| Three-native fusion | 0.6380 | **0.9977** | **0.7999** | **0.9923** |
| MiniLM candidate scorer | 0.4787 | 0.9910 | — | — |
| NLI candidate scorer | 0.4462 | 0.9876 | — | — |
| Shared linear baseline | 0.4985 | 0.9940 | — | — |
| Linear + MiniLM | 0.4845 | 0.9906 | — | — |
| Linear + NLI | 0.4780 | 0.9913 | — | — |
| Relative-margin control | 0.6419 | 0.9970 | — | — |

All 12 lexical Recall@10 gates pass. Among native/global-fusion references, only fusion passes global Recall@20: its conservative lower bound is **0.9871**, above 0.95. Fusion uses three query encoders and the same training-only score standardization as lexical fusion. This is complementary evidence across models, not source-only transfer or an encoder-saving result. Candidate scorers do not pass their improvement gates. [Primary metrics](cycle-7-primary-metrics.json), [global/alignment metrics](cycle-7-alignment-results.json).

**All 12 unknown-detection and all 12 calibrated-grounding gates fail.** Mixedbread has aliased-unknown precision 0.5625 and recall 0.1886, known commitment coverage 0.0114, and selective error 0.1707. Fusion has precision 0.5502, recall 0.2545, coverage 0.0442 and error 0.0638. Unknown acceptances count as errors. MiniLM's 20 accepted decisions have zero observed errors, but the adjusted Wilson upper bound is 0.2910; this is insufficient evidence of low risk. Mixedbread's set-valued NLL is 1.2060, uniform-gold Brier 0.6165 and ECE10 0.1863. Full risk–coverage curves, prior-shift strata and accepted-unknown counts are in the primary report.

## Conditioning and cross-model alignment

The following are three-seed mean global MRR values. The interval column is the envelope of the separately adjusted document and expression gain intervals; both must support the gate. Q = Qwen, B = BGE, M = Mixedbread, using the exact native views above.

| Direction | Exact training pairs per seed | Best unconditioned | Selected conditioned treatment | Gain | Adjusted gain interval envelope | Gain gate | Native noninferiority |
|---|---:|---:|---:|---:|---|---|---|
| Q → B | 10,000 | 0.2353 | 0.2586 | +0.0234 | [0.0171, 0.0300] | Fail: below 0.03 | Fail |
| Q → M | 10,000 | 0.3664 | 0.3664 | 0.0000 | [0, 0] | Fail | Fail |
| B → Q | 10,000 | 0.2558 | 0.3446 | +0.0888 | [0.0746, 0.1022] | **Pass** | Fail |
| B → M | 50,000 | 0.2524 | 0.2942 | +0.0418 | [0.0226, 0.0598] | **Pass** | Fail |
| M → Q | 10,000 | 0.1899 | 0.2942 | +0.1043 | [0.0892, 0.1212] | **Pass** | Fail |
| M → B | 50,000 | 0.0666 | 0.1520 | +0.0854 | [0.0718, 0.1002] | **Pass** | Fail |

The selected treatments distinguish conditioning before fitting from changing the target scoring metric of an unchanged map. Q→B and M→B select symmetric conditioning; B→Q selects source conditioning with conditioned scoring; Q→M selects source conditioning with native scoring and is functionally identical to its baseline on this population. B→M uses ridge with the selected target metric; M→Q uses an unconditioned orthogonal fit with the selected target metric. No source-only direction performs a target-query encoding.

M→B also passes the sense-gain gate against the strongest development-selected matched-supervision BGE control: **+0.0643** macro, document interval [0.0151, 0.1175], expression interval [0.0154, 0.1111]. Its mean macro is 0.4573 versus 0.3930 for that control. The other five sense gates fail. This isolated alias-assisted improvement coexists with weak global interoperability.

No bounded Householder or dense supervised adaptation wins the final direction selection. All matched supervised controls use the same training triples, negatives, three seeds and 100-update cap; objective and parameter differences are explicit. This is evidence about the tested bounded adapters, not a general impossibility result. The full registries preserve orthogonality, determinant parity, convergence, parameters, training costs and seed variation. [Map registry](cycle-7-map-registry.json), [learned maps](cycle-7-learned-map-registry.json), [matched controls](cycle-7-control-map-registry.json).

Native conditioning is a separate comparison. Qwen's selected tempering raises global MRR by 0.0484 to 0.6467, with both adjusted lower bounds positive, while macro changes by −0.0019. Mixedbread gains 0.0101 global MRR to 0.6385, with a near-zero expression lower bound, while macro changes by −0.0069. BGE gains 0.0061 MRR and 0.0247 macro, with intervals crossing zero. These cosine diagnostics do not establish calibration gains.

Both BGE↔Mixedbread 50k directions were admitted and completed for all seeds. Four Qwen-related 50k directions were unavailable because Qwen seed-1/seed-2 caches contain only 25,143/27,358 exact rows. No partial population substitutes for a 50k cell. [Expansion admission](cycle-7-expansion-admission.json).

## Spectra, readouts and joint paths

At 5k/seed 0, entropy effective ranks are 168.92 / 394.33 / 223.14 for Qwen/BGE/Mixedbread; participation ratios are 73.20 / 187.99 / 84.43. BGE and Mixedbread have numerical rank 1,023 and very large unfloored covariance condition numbers. Regularization and score geometry matter; dominant variance is not evidence of semantic relevance. The diagnostics cover sample-size dependence, cross-covariance, query/prototype distributions, hubness, norms and neighborhood overlap. Grouped uncertainty uses 2,000 resamples of fixed-subspace energy; it is **not** a bootstrap confidence interval from refitted eigenspectra. [Spectra](cycle-7-spectral-diagnostics.json), [uncertainty](cycle-7-spectral-uncertainty.json).

Held-out lexical and sense probes are unavailable in all six model/task cells because the expression-disjoint development split has no supported shared class labels. Position probes execute for all three models. Arbitrary BGE layer-12 or Mixedbread layer-24 target-token truncation is not documented MRL: six readout entries and their 36 prefix cells remain unavailable. Three initial Mixedbread attempts are preserved as ineligible. Frozen AdaWidth-inspired and PSD/ordered-eigenspace adaptations are explicitly bounded implementations, not reproductions of backbone training in the verified papers. [Probe results](cycle-7-probe-results.json), [readout repair](cycle-7-readout-eligibility-repair.json), [literature audit](cycle-7-literature.md).

Shared-anchor paths use identical 5k training populations, distinct from the stronger selected maps above. Direct paths win development selection for Q→B, Q→M and B→M; canonical paths for B→Q, M→Q and M→B. Canonical final MRR is 0.2071 / 0.1524 / 0.0430 in those latter directions, improving weak matched direct baselines but remaining far below target-native references. Two-hop MRR is lower than direct in all six directions. Algebraic cycle consistency does not establish semantic utility, and routing stays disabled. [Joint results](cycle-7-joint-results.json), [anchor diagnostics](cycle-7-joint-anchor-diagnostics.json).

## Adaptive width and measured cost

**All 12 tested quality–cost gates fail.** BGE's conditional PSD readout is the most promising candidate: mean width 76.09, global MRR 0.6289 versus native 0.6309, and macro 0.4164 versus 0.4028. Its adjusted MRR lower bounds reach −0.0169/−0.0164, and macro lower bounds −0.0283/−0.0253, exceeding the allowed 0.01 loss. Point estimates alone do not establish noninferiority.

| Conditional policy | Mean width | Measured retrieval/transform per query | Full reference per query | Measured saving | Estimated saving including encoder |
|---|---:|---:|---:|---:|---:|
| Qwen PSD | 1024 | 45.63 ms | 53.01 ms | 13.92% | 2.30% |
| BGE PSD | 76.09 | 6.57 ms | 51.04 ms | 87.12% | 49.85% |
| Mixedbread PCA | 1024 | 47.17 ms | 54.04 ms | 12.71% | 4.10% |

Each cost comparison measures 128 hash-selected queries and alternates execution order. BGE reads 1,141,235,240 bytes against the full reference's 13,789,822,976 bytes over that cohort. Qwen and Mixedbread select full-width fallback; their timing differences are implementation/I/O observations, **not dimensionality savings**. Their incremental path actually reads 14,930,897,920 bytes, more than the native full reference. Conditional live router decisions agree with cached policy decisions on every measured query.

The full reference skips an unnecessary common rotation and uses native cosine. Prefix paths pay all basis reads, direct/incremental transforms, norms and search costs. Reads may hit the OS page cache; physical DRAM/disk traffic is not measured. This per-query file-backed benchmark does not establish savings in a fully resident production index. Estimated totals add measured development batch-attributed encoder cost; the full encoder is always charged, with no transformer-compute saving claim. Fixed-256 and random/global escalation results, seed variation, prefix recall, calibration and index-build costs remain in [width results](cycle-7-width-results.json).

## Natural corrections and learned observations

| Observation arm | Snapshot correct / 3,944 | Incremental correct / 3,944 | Hybrid correct / 3,944 |
|---|---:|---:|---:|
| Conservative | 242 (6.14%) | 216 (5.48%) | 225 (5.70%) |
| Parser | 269 (6.82%) | 237 (6.01%) | 247 (6.26%) |
| Gold noncategorical spans and links | 3,293 (83.49%) | 3,293 (83.49%) | 3,293 (83.49%) |

All three preregistered incremental/hybrid correction comparisons fail. Parser incremental versus snapshot changes accuracy by −0.00811, adjusted dialogue interval [−0.01265, −0.00400]. The primary population includes all nonempty state changes: 1,147 disjoint replacements and 2,797 overlapping acceptable-set changes. Deletions are a separate descriptive stratum. Recovered-correction latency is right-censored at the next incompatible change or dialogue end; a zero median among recovered cases does not describe the many unrecovered cases.

Automatic exact span/link F1 is 0.0489 conservative and 0.0332 parser against partial SGD annotations. Gold supplies annotated spans/links rather than the full current slot state, explaining why even this arm is below perfect correction. The large automatic-to-gold gap supports prioritizing evidence extraction. Replay drift is zero for every observation/update arm on the fixed 64-dialogue mechanics subset. [Dialogue results](cycle-7-dialogue-metrics.json).

Across all 256 learned inputs, coreference emits 256 schema-valid outputs and the bounded generative model only nine. In the 128-row final cohort, coreference is valid on all rows but recovers only 3 of 52 annotated spans; the generative model is valid on four rows and recovers one span. Of its 124 invalid outputs, 122 reference hallucinated/unavailable source occurrences and two fail JSON parsing. Invalid output abstains and retains the exact base observations. Schema validity does not establish semantic correctness. Coreference alternatives remain alternatives, and model-produced relations remain unverified.

The generative extractor won development selection because its conservative invalid-output fallback preserved baseline performance while other learned arms hurt it. It does not improve final task-binding F1: 0.0450 versus base 0.0528; coreference is 0.0273 and parser 0.0316. Summed stored extraction times across all 256 rows are 39.79 seconds for coreference and 3,754.74 seconds for generation; the latter includes pause/contention and reused pilot-record timings, so it is not isolated throughput. Independent coreference, role, polarity and scope quality gates remain **unavailable**. [Active/component results](cycle-7-active-results.json), [failure census](cycle-7-failure-census.json).

## Relational inference, actual PLN and active evidence

Unary, pairwise, factor-graph, relational-score and actual PLN arms agree in both the 421 automatic and 241 gold task-binding cases. Automatic overall accuracy is 0.7625, but **known-binding accuracy is zero** across 92 known cases, including 15 retrieval misses. High overall accuracy mainly reflects unsupported-binding rejection. Gold known accuracy is 24/27 = 0.8889, with three retrieval misses; macro among retrieved gold classes is 1.0, which must not conceal those misses.

The selected natural graph prior produces **zero relational edges** across 97 automatic and 71 gold graphs. These final factor runs therefore do not test informative relational propagation. Small nonneutral graph behavior is covered by authored exact-oracle tests; the natural runs have zero nonconvergence and maximum exact-marginal discrepancy 2.22e−16. No natural lexical relation gold exists, so lexical relational/PLN gates remain **blocked**. Task-binding improvements are zero. Actual PLN issues 872 automatic and 24 gold queries, with 871/23 withdrawals and zero retained-state/rebuild truth drift. PLN strength/confidence remains distinct from normalized posterior. [Factor results](cycle-7-relational-results.json), [PLN metrics](cycle-7-pln-quality-metrics.json), [matched comparison](cycle-7-grounding-comparison.json).

On 128 final turns from 122 dialogues, conditional active acquisition reaches task-binding F1 **0.1041**, compared with base 0.0528, always-episodic 0.1083, random 0.0921, and fixed/global 0.0814. The conditional policy chooses 85 episodic retrievals, 24 base decisions and 19 abstentions; it chooses no stronger extractor. Conditional versus base is +0.0513, adjusted interval [0.0153, 0.0911], but base has zero additional action cost, so this is not a matched-cost gain.

Conditional versus fixed/global is +0.0227, interval [−0.0058, 0.0576]; versus random +0.0120, interval [−0.0157, 0.0457]. Controls have identical declared aggregate action budgets, but measured costs differ by 1.1–1.6%, outside the locked 1% parity tolerance. No compared policy accepts a calibrated exact-state commitment, so the selective-risk margin is inconclusive. Neither gain-at-matched-cost nor cost-saving diagnostics pass; independent semantic quality remains blocked. Episodic retrieval counts archive read, validation and chronological reconstruction. No duplicate packets were counted.

Final policies replay cached neural outcomes; they are not online final extractor dispatches. A separate eight-row development receipt executes chosen actions and fresh selected-extractor calls locally in 68.76 seconds. Concept-relation retrieval and real clarification responses are unavailable. Anytime evaluation reports modeled stage costs separately from the actual worker deadline tests. Its tiny zero-error accepted set inherits the same calibration limitation. [Live action receipt](cycle-7-live-action-results.json), [anytime metrics](cycle-7-anytime-metrics.json).

## Independent 4096D admission

Pinned Qwen3-Embedding-8B and Nemotron-3-Embed-8B use independent Qwen3/Ministral3 lineages and native 4096D outputs. Both checkpoints load with no missing, unexpected or mismatched tensors. The explicit identity is BF16 encoder execution, FP32 pooling/storage and FP64 downstream scoring; no quantizer or equivalence claim to an FP32 encoder is made. Nemotron uses isolated Transformers 5.3.0 with local standard runtime code. The miniature attention audit confirms suffix visibility rather than diagnosing a nonexistent default causal-mask bug.

Both screens pass all 16 suffix-evidence checks. Qwen's padding error is **0.0014491**, above the locked 0.001 tolerance, so its screen fails; Nemotron's is **0.0004643**, so its screen passes. Measured length-stratified per-row times are 10.1253 and 9.6967 seconds. The complete independent-family 1k forecast is **30,332.98 seconds**, versus **10,390.29 seconds** available under the original window and verification reserve. The joint pilot is blocked. All 4096D 1k/5k/10k/25k/50k paired cells are omitted; neither pilot admission call performs a partial paired forward run.

Qwen's first screen attempt was interrupted after two completed forwards and one in flight when the Transformers 5 loading metadata exposed a Python-set JSON serialization issue. The repair only serializes metadata as sorted lists; the failed attempt and subsequent complete retry are retained. The successful screens each contain 51 forwards. Nemotron adds 15,905,400,048 weight bytes; Qwen weights are reused. Higher-width resource omissions, deferred 2560D cells, unauthorized hosted 3072D cells and the incompatible KaLM EU license are itemized in the inventory and final registry. API spend is zero. [High-width results](cycle-7-highwidth-results.json), [model inventory](cycle-7-model-inventory.json).

## Numerical and runtime verification

Primary scores use FP64 arithmetic over the declared stored encoder vectors. All nine development FP32 global-order cells fail strict full-inventory ranking parity despite complete best-candidate and top-20 agreement. Maximum cosine errors range from approximately 1.88e−7 to 7.59e−7. Final lexical decisions and orders agree in all three native views, but only Mixedbread also passes the locked posterior-error threshold; Qwen/BGE fail it. These are different parity scopes and neither relaxes primary eligibility. All **39 common full-width orthogonal-rotation invariants pass**, maximum error 3.66e−15. [Numerical report](cycle-7-numerical-results.json).

The baseline passes 188 tests; the clean checkout at the global-lock revision passes **200 tests in 93.99 seconds**. Twelve fresh selected/baseline cached refits have zero error at tolerance 1e−8; all **777 completed map/readout array artifacts** have verified hashes and finite values. Fresh corpus reconstruction matches all four FEWS hashes exactly. These cached refits and archive reconstruction are distinct from re-encoding.

Fresh inference at the locked revision runs **14 new forwards over 56 input records** with result-cache reuse disabled. Maximum native raw-vector error is 1.92e−5 and candidate-score error 1.91e−6, within the declared 1e−4 tolerance. Weights and environment are reused; there is no independent download. Corpus reconstruction was verified at `6423463b2ccbf76d6995a24d12e6bbf07d44be7f`, and refits at `6ca868cad6ea7e1c317eeaf84d46d49a7b4483fd`; their relevant implementation is unchanged at the lock. [Fresh inference](cycle-7-fresh-inference.json), [refits](cycle-7-fresh-refits.json), [corpus](cycle-7-fresh-corpus.json), [tests](cycle-7-final-tests.json).

Actual Iter worker/channel invocation preserves the original response and reports zero replay drift through withdrawal/restart. Cold/warm/restart times are 3.597 / 0.404–0.429 / 3.916 seconds. Twelve budget probes exercise cooperative deadlines; short requests have small cancellation overhead. This is a fixed development lifecycle fixture, not natural semantic correction evidence. The actual pinned PeTTa worker bridge separately passes 16 cycles and four restarts. Experimental outputs remain untrusted data. [Runtime](cycle-7-runtime.json), [PLN worker regression](cycle-7-pln-worker-regression.json).

All nine history/fanout cells (64/1,024/16,384 packets × fanout 1/8/64) have zero posterior and replay drift. At 16,384 packets/fanout 64, indexed update takes 0.01797 seconds versus 41.18124 seconds for reference recomputation; indexed serialization, SQLite commit and persisted restart add 2.69558, 0.20662 and 3.40613 seconds. The payload is 70,181,784 bytes. These measurements separate dependency-local work from persistence and do not support a blanket O(1) claim. [Memory performance](cycle-7-performance.json).

## Resource accounting and exact omissions

All 80 registered jobs have finished: **76 completed and four failed attempts retained**. The first large-memory run hit its declared 1,800-second job timeout; a continuation completed under the original eight-hour numerical window. The other failures are the initial worker-bridge directory setup, the first clean-checkout symlink setup, and the interrupted Qwen loading-metadata attempt. No deadline was reset. The one unhealthy monitor sample is the enforced memory-job timeout, not an RSS, storage or sampling-gap breach.

| Recorded resource | Value | Locked limit / scope |
|---|---:|---|
| Maximum sampled aggregate registered RSS | 18,435,981,312 bytes (17.1698 GiB) | 32 GiB |
| Maximum sampled Cycle 7 artifact allocation | 26,368,249,856 bytes (24.5573 GiB) | 30 GiB |
| Minimum sampled free disk | 77,952,675,840 bytes (72.5991 GiB) | At least 30 GiB |
| Maximum monitor sampling gap | 1.43584 seconds | At most 5 seconds |
| Resource samples | 35,936 | Aggregate registered process trees |
| Neural job wall-time union | 10,612.87 seconds | Includes overlap only once |
| First neural start to last neural completion | 10,999.14 seconds (3.0553 hours) | Original six-hour window |
| Final numerical job completion | 09:21:11 UTC | Original deadline 14:06:05 UTC |
| Hosted API calls / spend | 0 / $0 | No API authorization |

The neural window began at 06:07:27 UTC, with deadline 12:07:27 and ten minutes reserved for verification; the numerical window began at 06:06:05 UTC. The CPU-only host is an Intel Xeon W-2225 with four physical/eight logical cores, no GPU and about 84 GB host RAM. Some jobs overlap unrelated host work and each other; pause/resume events remain in the receipts. Installed environments/package caches outside `.semantic/cycle-7` are not continuously included in the artifact meter. These are sampled maxima for the declared scope, not whole-host continuous maxima. CPU/electricity/disk/bandwidth dollar costs are unmetered. [Resources](cycle-7-resource-report.json), [environment](cycle-7-environment.json), [scheduling](cycle-7-neural-scheduling-events.json).

The final registry reconciles **1,372 preregistered plus 406 additional records = 1,778**. Records include experiments, explicit gates and availability decisions, so counts are not all model fits:

| Status | Records | Meaning |
|---|---:|---|
| Executed | 1,430 | Completed experiments/controls, without implying a passed quality gate |
| Passed | 69 | 18 research, 39 numerical invariants, 12 engineering gates |
| Failed | 62 | 52 research, nine strict FP32 gates, one Qwen screen |
| Unavailable | 190 | 144 Qwen-related 50k cells, 36 unsupported MRL prefix cells, six held-out probes, four missing independent evidence sources |
| Resource-blocked | 15 | Five paired sample sizes each at 4096D, 5120D and 5376D |
| Unauthorized | 7 | Five hosted 3072D cells, API availability and KaLM license decisions |
| Deferred | 5 | 2560D sample-size cells behind the prioritized independent 4096D admission |

The four failed process attempts are distinct from these 62 failed gates. Correction and auxiliary task-binding diagnostics retain their own denominators and outcomes in their reports; unavailable independent semantic endpoints are not converted into successful tests. Full cell IDs and evidence paths are in the [reconciled registry](cycle-7-planned-cells.json), with the [original registry](cycle-7-planned-cells-preregistered.json) preserved.

## Figures and next cycle

![Spectra, transfer gain, adaptive width, memory cost and active task-binding diagnostics](cycle-7-comparisons.png)

[SVG](cycle-7-comparisons.svg) · [PDF](cycle-7-comparisons.pdf). Transfer error bars show the envelope of adjusted document/expression intervals. Width savings do not pass the joint quality–cost gate; the memory panel excludes separately reported persistence costs, and the active panel uses task-binding annotations rather than independent semantic gold.

The next cycle should acquire independently reviewed occurrence, referent, polarity, modality, attribution, temporal scope and correction evidence, including genuinely unresolved cases. Use a new sealed evaluation to separate extraction error, retrieval miss, contradiction and missing sense, and fit/validate calibration under representative prevalence shifts. Test episodic evidence with informative natural relations and measurable commitments before expanding the policy's action set.

For alignment, retain the successful conditioning directions as hypotheses, preserve the native-noninferiority requirement, and test whether complementary fusion can be distilled or routed under a new cost-controlled protocol. BGE adaptive width merits a larger independent noninferiority study and a resident-index benchmark. The blocked 4096D pair needs a separately authorized feasible resource plan and a passing Qwen padding screen before any paired fit. Ontology discovery, autonomous grounding, reliability routing and experimental defaults remain disabled.
