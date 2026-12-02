# Cycle 6 results

Cycle 6 does **not** establish useful calibrated grounding. The two tested
candidate-conditioned cross-encoders underperform the development-selected
Mixedbread baseline on fresh FEWS mentions; no method passes either the
aliased-unknown or known-grounding gate. Incremental dialogue correction does
not improve on matched snapshot reconstruction. Actual PLN mechanics reproduce,
but the natural binding experiment establishes no gain over its relational
control. These results concern the pinned models, representations, calibration
and populations tested here; they do not disprove candidate conditioning or
incremental reasoning in general.

All experimental defaults remain off. Routing, autonomous commitment and
ontology discovery are not enabled. The useful outcome is a reproducible set of
negative results, working opt-in evidence contracts, and a clearer account of
where retrieval, discrimination, observation extraction and calibration fail.

The [protocol](cycle-6-protocol.md) was committed before new-model inference.
Global [selection](cycle-6-selection-lock.json) and
[calibration](cycle-6-calibration-lock.json) locks were committed at
`119acb08b3f4e3aef9d238ef593fc1669d8bcea8` while final annotation files were mode
`000`. Only then were labels released. All model, map, template, threshold and
resource admissions were fixed before final evaluation. The optional global
reranker continued label-blind inference concurrently with CPU evaluation;
final outcomes did not change its admitted cell or inputs.

| Locked gate | Outcome |
|---|---|
| Candidate macro gain | 0/4 comparisons pass across zero-shot and matched-label tracks |
| Lexical shortlist recall | 9/9 native/transferred arms pass at selected K=10 |
| Global shortlist recall | 0/3 native views pass at selected K=20 |
| Global transfer noninferiority | 0/6 directions pass |
| Aliased-unknown recognition / known grounding | 0/12 methods pass either gate |
| Natural correction gain | 0/3 comparisons pass |
| PLN utility | 0/4 paired comparisons pass |
| Replay / retained-state retraction | Pass at zero measured drift in the exercised fixtures |
| Engineering | 188 tests pass; original channel return preserved |

## Populations and statistical contract

FEWS final evaluation contains **5,000 mentions** from 4,334 declared quotation
source groups and 3,096 expressions: 3,828 known, 868 aliased withheld-sense
unknowns, and 304 empty-alias cases. There are 587 multiword mentions and 462
expressions with multiple observed known senses. The primary macro endpoint
balances 1,435 mentions across 1,107 sense groups within those 462 expressions;
micro accuracy and MRR use all 3,828 known mentions. Multi-gold labels are
preserved. The scoped dictionary contains 27,025 concepts, not all Wiktionary.
The task provides the target occurrence/expression; it is not automatic WSD.

Training/calibration/development/final counts are 2,036/1,105/1,200/5,000.
Expression and normalized source groups are disjoint, with duplicate and prior
Cycle 3–5 overlap exclusion. The [leakage audit](cycle-6-leakage-audit.json)
passed before labels opened. Source-title variants can still obscure shared
books; pretraining exposure is unknown. Inventory definitions are intentionally
visible. Hash withholding creates artificial unknown prevalence: 25.52% in
calibration versus 23.44% final. The source and text-hash manifests exclude raw
contexts/definitions; some provenance and expression identifiers remain.

The genuinely unresolved-context target is **0/200**, not satisfied by withheld
senses. No independent human annotation review was available. Authored minimal
pairs are diagnostics only. The auxiliary WiC-TSV holdout has 38 inputs and 13
positives; official test labels are unavailable. SGD contributes 2,000 final
dialogues, 20,152 user turns and 4,088 nonempty state changes across 1,443
dialogues. It is crowd-paraphrased simulated task dialogue, and state changes
are correction proxies rather than independently annotated pragmatic corrections.

Paired comparisons use 2,000 bootstrap replicates, seed 6. WSD uses both source
and expression clustering. Tables below retain both adjusted intervals or their
explicitly labeled conservative envelope. Multiplicity families are two candidate
scorers within each track, six transfers, three correction comparisons and four
PLN comparisons. Ratio intervals combine grouped bootstrap and Wilson bounds.
A completed experiment is not a passed gate; small accepted subsets cannot
certify rare-error performance.

## Candidate discrimination and calibration

The zero-shot comparator was selected on development as `native-2` (Mixedbread).
“Zero-shot” means no new task fitting; the relevance and NLI checkpoints have
upstream supervision. Qwen uses the exact target-conditioned bi-encoder carrier;
BGE and Mixedbread retain the frozen target-token readouts. Fusion consumes three
query encoders. Matched-label linear arms use identical retained training labels
and frozen features; no transformer fine-tuning ran.


| Method | Known macro | Known micro | MRR | NLL | Brier | ECE10 |
|---|---|---|---|---|---|---|
| Lexical overlap | 0.3378 | 0.4203 | 0.6257 | 1.4111 | 0.6887 | 0.0350 |
| Frequency prior | 0.2690 | 0.3798 | 0.5971 | 1.4283 | 0.6973 | 0.0617 |
| Qwen target-conditioned | 0.5404 | 0.5954 | 0.7545 | 1.3232 | 0.6468 | 0.1200 |
| BGE native | 0.3577 | 0.4363 | 0.6465 | 1.4184 | 0.6880 | 0.0428 |
| Mixedbread native | 0.6078 | 0.6416 | 0.7843 | 1.3332 | 0.6526 | 0.1498 |
| Three-encoder fusion | 0.6099 | 0.6507 | 0.7914 | 1.0988 | 0.5581 | 0.0354 |
| Matched-label linear | 0.5246 | 0.5841 | 0.7464 | 1.2132 | 0.6055 | 0.0400 |
| Relevance candidate | 0.4366 | 0.4838 | 0.6738 | 1.3567 | 0.6652 | 0.0568 |
| NLI candidate | 0.3638 | 0.4574 | 0.6579 | 1.3992 | 0.6798 | 0.0649 |
| Linear + relevance | 0.5143 | 0.5792 | 0.7440 | 1.2210 | 0.6084 | 0.0422 |
| Linear + NLI | 0.4780 | 0.5588 | 0.7312 | 1.2408 | 0.6183 | 0.0267 |
| Mixedbread + margin-only rejection | 0.6078 | 0.6416 | 0.7843 | 1.3524 | 0.6593 | 0.1104 |


Proper scores include all 5,000 mentions: NLL sums acceptable gold mass, Brier
uses a uniform distribution over acceptable gold, and ECE uses ten bins.
All primary inputs completed with zero inference failures. The implementation
retains failed inputs as errors/abstentions with explicit proper-score penalties.


| Candidate comparison | Macro difference | Adjusted source CI | Adjusted expression CI | Gate |
|---|---|---|---|---|
| Relevance candidate vs Mixedbread native | -0.1712 | [-0.2110, -0.1358] | [-0.2098, -0.1326] | FAIL |
| NLI candidate vs Mixedbread native | -0.2441 | [-0.2876, -0.2119] | [-0.2838, -0.2066] | FAIL |
| Linear + relevance vs Matched-label linear | -0.0103 | [-0.0295, 0.0074] | [-0.0278, 0.0074] | FAIL |
| Linear + NLI vs Matched-label linear | -0.0466 | [-0.0775, -0.0217] | [-0.0740, -0.0182] | FAIL |


The discrimination gate requires a gain of at least .05 and both adjusted lower
bounds above zero. Neither zero-shot candidate model nor either matched-label
augmentation passes. This is not a failure of execution: all 45,738 lexical
candidate pairs per selected model were scored. Relevance selected the `meaning`
carrier and NLI selected `json` on development; unselected carriers remain
nonfinal diagnostics.


| Method | Known coverage | Accepted | Selective error | Accepted unknowns | Aliased unknown recall | Precision |
|---|---|---|---|---|---|---|
| Lexical overlap | 0.0026 | 10 | 0.4000 | 0 | 0.0035 | 0.3750 |
| Frequency prior | 0.0000 | 0 | — | 0 | 0.0000 | — |
| Qwen target-conditioned | 0.0102 | 50 | 0.2200 | 11 | 0.0000 | — |
| BGE native | 0.0000 | 0 | — | 0 | 0.0000 | — |
| Mixedbread native | 0.0128 | 58 | 0.1552 | 9 | 0.0000 | — |
| Three-encoder fusion | 0.0724 | 292 | 0.0753 | 15 | 0.0012 | 0.5000 |
| Matched-label linear | 0.0170 | 68 | 0.0588 | 3 | 0.0000 | — |
| Relevance candidate | 0.0104 | 40 | 0.0000 | 0 | 0.0000 | — |
| NLI candidate | 0.0042 | 16 | 0.0625 | 0 | 0.0161 | 0.4000 |
| Linear + relevance | 0.0191 | 78 | 0.0897 | 5 | 0.0265 | 0.6053 |
| Linear + NLI | 0.0131 | 51 | 0.0196 | 1 | 0.0000 | — |
| Mixedbread + margin-only rejection | 0.0282 | 114 | 0.0702 | 6 | 0.0000 | — |


**All 12 methods fail both grounding and aliased-unknown gates.** Relevance
accepts 40/3,828 known cases with zero observed errors, but coverage is only
.0104 (conservative CI [.0071,.0142]) and the error upper bound is .0876.
Zero observed errors therefore cannot establish the <=.05 risk target. NLI
accepts 16 cases, one wrong; its accepted sample is too small to certify risk,
and coverage .0042 already fails the >=.20 requirement. NLI detects only
14/868 aliased unknowns: recall .0161 [.0069,.0274], precision 14/35=.4000
[.2051,.6062]. Relevance rejects none at its locked threshold.

Even the highest-coverage three-encoder fusion reaches only .0724 known coverage
[.0625,.0823], with 22/292 accepted errors (.0753, upper bound .1151), including
15 accepted unknowns. The margin-only control reaches .0282 coverage and .0702
error. Empty-alias detection is reported separately and cannot pass semantic
unknown recognition. Full risk-coverage curves, subgroup counts and uncertainty
are in [primary metrics](cycle-6-primary-metrics.json).

Aliased-unknown ranking is weak even before thresholding: AUROC/AUPRC are
.6236/.2826 for relevance, .6292/.2878 for NLI, .6723/.3523 for Mixedbread, and
.6741/.3432 for the margin control. Those rankings use 4,696 alias-bearing inputs;
final artificial aliased-unknown prevalence within this subset is 18.48%.

## Lexical shortlists versus global retrieval

All nine native/transferred lexical retrieval arms selected K=10 on development.
They pass the .95 recall gate including conservative lower bounds. The table
reports known recall and macro accuracy after the additional reranker; the
retrieved gold miss remains an end-to-end error. No target query embedding is
computed in source-only transferred retrieval, but cross-encoder calls are
additional computation.


| Lexical retrieval | Recall@10 | Conservative CI | Retrieval macro | + relevance macro | + NLI macro |
|---|---|---|---|---|---|
| native-0 | 0.9909 | [0.9871, 0.9942] | 0.5404 | 0.4412 | 0.3663 |
| native-1 | 0.9801 | [0.9742, 0.9859] | 0.3577 | 0.4448 | 0.3629 |
| native-2 | 0.9922 | [0.9886, 0.9951] | 0.6078 | 0.4400 | 0.3666 |
| transfer-0-1 | 0.9799 | [0.9744, 0.9851] | 0.4143 | 0.4370 | 0.3658 |
| transfer-0-2 | 0.9880 | [0.9840, 0.9914] | 0.5884 | 0.4406 | 0.3671 |
| transfer-1-0 | 0.9841 | [0.9777, 0.9895] | 0.3909 | 0.4374 | 0.3634 |
| transfer-1-2 | 0.9807 | [0.9744, 0.9860] | 0.3503 | 0.4384 | 0.3649 |
| transfer-2-0 | 0.9903 | [0.9861, 0.9940] | 0.5115 | 0.4391 | 0.3667 |
| transfer-2-1 | 0.9692 | [0.9614, 0.9764] | 0.3203 | 0.4372 | 0.3621 |


These successes use the provided expression's aliases. Global retrieval searches
all 27,025 scoped concepts without that lexical restriction and fails the gate
for every native view at the development-selected K=20:


| Global native view | Recall@20 | Conservative CI | Gate |
|---|---|---|---|
| Qwen | 0.8002 | [0.7850, 0.8148] | FAIL |
| BGE | 0.9336 | [0.9227, 0.9437] | FAIL |
| Mixedbread | 0.8056 | [0.7908, 0.8198] | FAIL |


K=2/5/10/20, exhaustive lexical scoring and gold-containing candidate-oracle
results are preserved in [shortlist metrics](cycle-6-shortlist-metrics.json).
For Mixedbread at K=10, inserting acceptable gold improves relevance macro only
from .4400 to .4415 and NLI from .3666 to .3683; gold-containing retrieval does
not repair the candidate discrimination deficit. Global exhaustive scoring over
27,025 definitions per mention was deferred as a separate resource tier.

The locked global resource plan selected BGE retrieval at K=20 and admitted
only relevance reranking. It completed all 146,100 nontraining pairs (30,391
reused lexical pairs, 115,709 new pairs) with 3,616 new forward
calls and 0 failed final observations. Known macro accuracy is
**0.2565**, micro accuracy 0.2531, MRR 0.3976, and retrieval
recall 0.9336. The final population remains 5,000 mentions / 3,828 known.
This exploratory arm is uncalibrated global shortlist reranking, not an open-set
or exhaustive-global-scoring result. It uses one retrieval query encoder plus
an additional cross-encoder. Full output is in
[global reranking metrics](cycle-6-global-rerank-metrics.json).

The global relevance cell took 1263.18 supervised seconds against its
1,616.69-second forecast. NLI global reranking was blocked **before final label
release**: its complete-cell forecast was 8,117.78 seconds, exceeding the
remaining tier after the admitted relevance cell and verification reserve.
Its lexical and auxiliary experiments did complete; no partial global NLI sample
was substituted. The original resource plan remains unchanged.

## Cross-model alignment

There are 68 registered 1024D maps: 48 pilot cells and 20 admitted 50k cells.
Thirty-six pilot fits are new; 12 pilot orthogonal and 20 50k maps reuse verified
Cycle 5 representations/maps. Mixedbread→BGE did not meet the locked .01 pilot
improvement rule (10k minus 5k MRR = −.002806), so its 50k cells were not opened.
Only six development-selected maps enter final comparisons. Same-space identity
controls reproduce exactly; orthogonal/ridge/shuffled/random development controls,
rank, conditioning, normalization and map hashes remain in the
[map registry](cycle-6-alignment-registry.json).

| Direction / selected map | Global MRR | Target-native MRR | Difference | Adjusted source/expression CI envelope | Gate |
|---|---|---|---|---|---|
| Qwen→BGE / 50000 orthogonal | 0.2242 | 0.5825 | -0.3583 | [-0.3801, -0.3363] | FAIL |
| Qwen→Mixedbread / 50000 orthogonal | 0.3293 | 0.5656 | -0.2363 | [-0.2578, -0.2173] | FAIL |
| BGE→Qwen / 50000 ridge | 0.1437 | 0.5342 | -0.3906 | [-0.4135, -0.3650] | FAIL |
| BGE→Mixedbread / 50000 orthogonal | 0.1917 | 0.5656 | -0.3739 | [-0.4000, -0.3451] | FAIL |
| Mixedbread→Qwen / 50000 ridge | 0.1224 | 0.5342 | -0.4118 | [-0.4327, -0.3914] | FAIL |
| Mixedbread→BGE / 5000 ridge | 0.0377 | 0.5825 | -0.5447 | [-0.5647, -0.5258] | FAIL |

All six fail the −.05 noninferiority margin. Native global MRR is .5342/.5825/.5656
for Qwen/BGE/Mixedbread, so these failures are against meaningful native retrieval,
not a near-floor comparator. Both group-specific intervals appear in
[alignment metrics](cycle-6-alignment-metrics.json). Source-only transfer requires
zero target query encodings; target-native dictionary vectors are reused. The
fresh dictionary and occurrence population does not support enabling routing.

Transferred top-1 occupancy ranges from 1,617 to 3,566 distinct concepts across
5,000 queries, versus 3,557–3,799 natively. Mixedbread→BGE concentrates 3.16% of
top-1 results on one concept and 13.22% on its top ten; these are hubness
diagnostics, including unknown contexts, not intrinsic-dimension estimates.

Every transfer also fails exact FP32/FP64 ranking eligibility: top-1 decisions
agree, but acceptable-gold rank changes for some queries, or top-20 order changes.
The worst top-20 agreement is .9996 and worst gold-rank agreement .9986. Small
numerical changes are insufficient for the strict declared exact-order gate.

![Paired candidate accuracy and transfer MRR differences with adjusted interval envelopes](cycle-6-comparisons.png)

[Vector SVG](cycle-6-comparisons.svg) · [PDF](cycle-6-comparisons.pdf). Bars are
the envelope of both source- and expression-clustered adjusted intervals, not a
new pooled confidence interval. Candidate success additionally requires a .05
point gain and both lower bounds above zero; transfer requires both lower bounds
at least −.05.

## Natural observations and incremental correction

All nine arms consume matched observation inputs within each extractor family.
Snapshot means reconstruction from the latest observed prefix slot summary;
it is not a new transformer forward over every full prefix. Incremental arms
use calibrated observation weights. The gold arm provides annotated spans and
links, not the complete gold state. No automatic arm receives gold target bounds
or gold service IDs.


| Extractor/update | Corrected / 4,088 | Rate | Joint state accuracy | Recovered / censored |
|---|---|---|---|---|
| conservative/snapshot | 270 | 0.0660 | 0.0467 | 271 / 3817 |
| conservative/incremental | 242 | 0.0592 | 0.0463 | 243 / 3845 |
| conservative/hybrid | 250 | 0.0612 | 0.0463 | 251 / 3837 |
| parser/snapshot | 287 | 0.0702 | 0.0062 | 288 / 3800 |
| parser/incremental | 262 | 0.0641 | 0.0064 | 263 / 3825 |
| parser/hybrid | 270 | 0.0660 | 0.0064 | 271 / 3817 |
| gold/snapshot | 3453 | 0.8447 | 0.1801 | 3453 / 635 |
| gold/incremental | 3451 | 0.8442 | 0.1801 | 3451 / 637 |
| gold/hybrid | 3451 | 0.8442 | 0.1801 | 3451 / 637 |

| Paired correction comparison | Difference | Adjusted dialogue CI | Gate |
|---|---|---|---|
| conservative/incremental vs conservative/snapshot | -0.0068 | [-0.0104, -0.0039] | FAIL |
| parser/incremental vs parser/snapshot | -0.0061 | [-0.0101, -0.0026] | FAIL |
| parser/hybrid vs parser/snapshot | -0.0042 | [-0.0072, -0.0010] | FAIL |


The >=.10 correction gain gate fails in all three preregistered comparisons.
The parser snapshot achieves 287/4,088 corrections; parser incremental achieves
262/4,088. Latency is censored at the next incompatible gold change/deletion or
dialogue end; median latency among recovered events is zero, not evidence that
unrecovered events are fast. Text-free event trajectories are published.

The denominator includes 1,187 disjoint replacements and 2,901 overlapping
acceptable-value-set changes; descriptive subgroups preserve this distinction
without changing the primary population. There are 62 deletion events, reported
separately. Parser and conservative automatic extraction remain the main
observed bottleneck; gold-span/link correction is about 84%, still not perfect.

On the fixed 64-dialogue component subset (592 user turns, 242 annotated slot
spans), actual production conservative extraction covers 201/242 bounds (.8306),
and the parser adapter 188/242 (.7769). They propose 5,899 and 6,565 semantic
spans, respectively. SGD does not annotate every semantic span, so unrestricted
precision/F1 is not identifiable. Linked-slot precision/recall/F1 on all final
turns is .0528/.0650/.0583 for conservative extraction (546 true positives,
10,336 predictions, 8,396 gold mentions), and .0244/.0815/.0376 for the parser
(684 true positives, 27,993 predictions). The parser gains linked-slot recall
but loses precision and F1. See [dialogue metrics](cycle-6-dialogue-metrics.json).
The parser emits 3,646 relations, 1,058 unresolved reference spans and two
possible-correction links on the component subset. No independently annotated
coreference, scope or retraction targets are available; those component gates
remain inconclusive. No learned coreference resolver was evaluated.

Ledger replay on the fixed natural subset has zero posterior drift. Its 4:1
structural support fixture validates replay mechanics, not calibrated posterior
quality. Candidate worker packets separately convert calibrated posteriors
relative to their fitted prior and replace correlated snapshots atomically;
they do not multiply overlapping snapshots as independent evidence.

## Actual PLN quality and retraction

Actual PeTTa/PLN.Query uses revision
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. The natural target is current
slot-value binding compatibility, not lexical WSD. Automatic and gold arms
have identical inventories/evidence within their three matched reasoning
conditions. Truth-value conversion is calibrated separately from raw
`(stv strength confidence)`; no truth value is treated directly as a posterior.


| Arm/reasoning | Cases | Overall accuracy | Known cases | Known accuracy | Accepted | PLN queries |
|---|---|---|---|---|---|---|
| automatic/none | 363 | 0.7906 | 70 | 0.0000 | 0 | 0 |
| automatic/relational | 363 | 0.7961 | 70 | 0.0143 | 0 | 0 |
| automatic/pln | 363 | 0.7961 | 70 | 0.0143 | 0 | 774 |
| gold/none | 246 | 1.0000 | 31 | 1.0000 | 31 | 0 |
| gold/relational | 246 | 1.0000 | 31 | 1.0000 | 31 | 0 |
| gold/pln | 246 | 1.0000 | 31 | 1.0000 | 31 | 31 |

| PLN paired against | Difference | Adjusted dialogue CI | Gate |
|---|---|---|---|
| automatic/none | 0.0055 | [0.0000, 0.0177] | FAIL |
| automatic/relational | 0.0000 | [0.0000, 0.0000] | FAIL |
| gold/none | 0.0000 | [0.0000, 0.0000] | FAIL |
| gold/relational | 0.0000 | [0.0000, 0.0000] | FAIL |


Automatic observations yield 363 cases from 62 dialogues: 70 known, including
13 known retrieval misses, and 293 unsupported binding cases with candidates.
PLN gets only 1/70 known cases right and accepts no cases at .95 confidence.
Its .7961 overall accuracy mainly reflects unsupported-binding rejection;
precision .8182 and recall .9829 on that proxy do not establish lexical
missing-sense detection. The gold arm contains 31 known cases and 215
empty-candidate unsupported cases; its 1.0 overall score is consequently an
easy, sparse binding task, not perfect natural semantic understanding.

There are only five automatic correction cases (all wrong), 23 gold correction
cases (all right), and zero negated cases. Automatic correction utility and
natural contradiction quality are therefore inconclusive. The primary binding
utility gate fails: PLN ties the relational control and its tiny gain over no
reasoning has adjusted lower bound zero. Lexical WSD PLN quality remains blocked
by missing relation/scope annotations.

Final actual queries cost 6.2605 seconds for 774 automatic candidates and .5746
seconds for 31 gold candidates. Retained-state withdrawal/re-inference matches
full rebuild exactly (773/30 withdrawals). Separately, the actual persistent
worker bridge completes 16 update cycles and four restarts with zero drift.
The new cyclic-rule fixture checks nine stages, 18 candidate comparisons and
two rule cycles, including repeated stamps, independent/conflicting supports and
withdrawal: zero truth drift in .2698 seconds. These validate the application
bridge's dependency pruning; they are not automatic PLN retraction or an
independently annotated contradiction-quality result.

## Anytime execution, performance and numerical limits

The scheduler uses global development-estimated risk reduction per modeled
cost. It does not estimate information gain separately for each new context.
Cached replay compares 5,000 fixed final observations; no new final-dependent
policy fit occurs. At two operations, adaptive selects Mixedbread (.0732 modeled
seconds) while fixed selects Qwen (.2400 seconds). Known coverage is .0128 versus
.0102, and accepted error .1552 versus .2200. At four operations, adaptive ends
with relevance (.3650 seconds), accepting 40 cases with zero observed errors;
fixed ends with Mixedbread (.3516 seconds), accepting 58 with nine errors.
The adaptive policy still fails the grounding coverage/risk-bound requirements.

All observations abstain when no semantic stage fits. Cached times exclude
inventory construction and allocate nonfinal batch cost per input; they are
not wall-clock guarantees. Actual cold/warm/restart candidate worker times are
3.2932/.4075–.4376/3.5465 seconds. Twelve separate fixed/adaptive operation/time
probes exercise real storage and worker deadlines: .05-second budgets return
suspended in about .064 seconds, and .5-second budgets in about .52 seconds.
These are cooperative deadlines with measured overhead, not hard real-time
bounds. One-operation probes do not ground without candidate evidence.

The real channel subprocess preserves its original return and publishes semantic
context as untrusted data; the worker cancels cleanly and replay drift is zero.
No hosted LLM agent loop or evidence-acquisition service ran. The channel uses
the existing Iter interpreter and its installed import dependencies, while the
semantic worker uses the pinned Python 3.11 research environment.

Nine ledger cells cover 64/1,024/16,384 packets and active fanout 1/8/64. Every
indexed/full-recompute/replay/restart comparison has zero posterior drift. At
16,384 packets and fanout 64, one measured indexed update takes .0275 seconds
versus 34.02 seconds for full recomputation; serialization takes about 2.96
seconds, restart 5.09 seconds, and the payload is about 70.18 MB. Histories use
replacing snapshots and bounded active spans. This is not an O(1) total-history,
persistence or general throughput claim. Detailed cells are in
[performance metrics](cycle-6-performance.json).


| Native arithmetic comparison | Max posterior error | Best parity | Full lexical order parity | Eligibility |
|---|---|---|---|---|
| native-0 | 1.22e-06 | 1.0 | 1.0 | FAIL |
| native-1 | 1.79e-05 | 1.0 | 0.9998 | FAIL |
| native-2 | 2.1e-06 | 1.0 | 1.0 | FAIL |


All three FP32 cosine paths fail the locked 1e-6 posterior/exact-order criterion,
although best candidates and calibrated decisions agree. FP64 remains the
reported reference; encoder outputs are stored FP32 in both arithmetic arms.
This precision gate is separate from fresh-batch reproduction tolerance 1e-4.
No threshold was relaxed after observing these errors.

## Auxiliary evidence and omitted work

WiC-TSV auxiliary accuracy is 15/38=.3947 for relevance, with conservative CI
[.2368,.5528], and 25/38=.6579 for NLI, CI [.4989,.7895]. AUROC is .4123/.6738;
NLL .7113/.6326. The 38-input holdout is the previously uninspected official
**development** set after prior-overlap exclusion, not the unpublished-label
official test. Neither result substitutes for the FEWS endpoint.

Thirteen authored candidate diagnostics cover prefix/suffix evidence, negation,
modality, quotation, attribution, conflicting clues, correction, distractors,
shuffled context, swapped definitions, long definitions and carrier paraphrase.
Reversed order/batch decisions agree exactly; NLI raw score differences reach
7.82e-6. NLI agreement with authored references is .80 on negation, .40 on
correction and .525 on long definitions. Shuffled/conflicting contexts have no
unique correctness label. These cases are not independently reviewed semantic
gold; carrier paraphrases do not establish broad semantic paraphrase invariance.

The [cell registry](cycle-6-planned-cells.json) records every planned/attempted
cell. Missing work includes independent human review, genuinely unresolved gold,
learned coreference and scope validation, lexical PLN utility, prototype-geometric
dispersion calibration, fresh 768D controls, 2560/4096D/MRL studies, hosted/generative
comparisons and autonomous evidence acquisition. No compressed surrogate replaces
a missing native-width model. Earlier Cycle 1–5 reports remain unchanged.

## Verification, costs and publication

Baseline verification at `28fe0ddfb2cce6b263ccdfc20a3811ecd14719dd` passes 173 tests
and reproduces six selected cached fits exactly. Cycle 6 clean-checkout testing
at the committed locks passes **188 tests in 155.13 seconds**. Earlier verification
attempts are preserved. Fresh inference makes new forwards on 16 development
candidate pairs per scorer and four queries/four definitions per native model;
all match within 1e-4. All 68 map files and full encoding caches verify, and six
selected numerical refits match exactly at tolerance 1e-8. Rebuilding FEWS from
the pinned archive reproduces rows, inventory, label and manifest hashes exactly.
These checks reuse dependencies, pinned weights, source archives and training
representations; they are not independent downloads or independent replication.

The first channel verification attempt failed because the harness used the
research interpreter without Iter's `openai` import. The existing channel
interpreter repair passes; the failure is retained. Earlier preserved repairs
cover source-prefixed SGD IDs, WiC definition alternatives and natural PLN
knownness based on full inventory rather than retrieved candidates. All occurred
before final scoring, invalidating zero final scores. No final-dependent metric
or selection repair was made. A final import-order lint cleanup changes no logic.

The original six-hour neural window began 2026-12-02 10:10:43 UTC; regular
forwards had to stop at 16:00:43 and the absolute deadline was 16:10:43.
The last neural job finished at **2026-12-02T14:11:53.328764+00:00**, without a clock reset or overrun.
The union of monitored inference-job wall time was
3.732 hours; this includes loading, checks and
retries and is not isolated forward-pass time.

Across 15,736 samples, maximum observed aggregate experiment RSS was
8.499 GiB against 32 GiB; maximum Cycle 6 asset-directory size
was 2.800 GiB against 30 GiB; minimum free disk was
99.000 GiB against 30 GiB. Maximum observed sampling gap was
1.212 seconds, with zero unhealthy samples. These are sampled
peaks of registered process trees, excluding unrelated workloads, not continuous
system maxima. CPU-only jobs overlapped some inference; timings reflect shared
machine contention. 52 guarded jobs completed and 3 preserved attempts failed.
The [resource report](cycle-6-resource-report.json) records every command,
attempt, exit and log/sample hash; the [failure census](cycle-6-failure-census.json)
separates execution failures, unavailable cells and failed research gates.

API spend is **$0**, with no paid calls, GPU, private-data transmission or service
deployment. CPU/electricity/disk/bandwidth costs are local and unmetered.
All experimental defaults remain disabled. Continue research on calibrated
known/unknown separation, automatic observation/link quality and full-context
cross-model compatibility before adding ontology-discovery features.

See the [package matrix](cycle-6-package-matrix.md),
[reproduction commands](cycle-6-reproduction.md),
[validation receipt](cycle-6-validation-receipt.json),
[failure census](cycle-6-failure-census.json) and
[artifact manifest](cycle-6-artifact-manifest.json). Publication targets
`fork` (`machieke/iter`), branch `research/semantic-perception`; final Git and
GitHub API SHA agreement is reported after the push, outside this self-hashed
artifact bundle.
