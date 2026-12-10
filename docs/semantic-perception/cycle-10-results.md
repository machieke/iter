# Cycle 10 results — contextual atoms in ordinary cognition

Cycle 10 delivers an opt-in perception/cognition loop backed by actual PeTTa
atoms. The main agent can inspect contextual claims, follow native relations,
request bounded refinement, and observe a source-scoped correction after restart.
It keeps observations, unresolved proposals, attention and derived suggestions
distinct. Experimental defaults and permanent ontology promotion remain off.

The independent component evidence is mixed. Contextual coreference gains **7.14
percentage points in macro F1**, passing its prespecified component gate, but
precision is only **6.50%**. Automatic relation macro F1 is **1.34%**. Both selected
cross-model maps fail target-native noninferiority. Graph attention saves no
operations over FIFO in the authored workload. Full contextual quality and
downstream utility remain **BLOCKED_ANNOTATION**; calibration is **UNAVAILABLE**.

The frozen baseline is `81598b89d975c64c38388329be2b1b2b94855dbf`. Implementation
`6efa4545b62381f232ac6f638c94c01ae8b79d01` and selection/calibration commit
`4db311a42837f445892b298c93365a95e31f7704` precede final-label access. Later commits
add validation and reporting, not changes to frozen models or thresholds.
The [protocol](cycle-10-protocol.md), [architecture audit](cycle-10-architecture-audit.md),
[selection](cycle-10-selection.json), [work-package matrix](cycle-10-package-matrix.md)
and [reproduction guide](cycle-10-reproduction.md) describe the contracts.

## Acceptance and scope

| Gate | Outcome | Evidence or limitation |
|---|---|---|
| Native insertion, ordinary main loop, correction and restart | PASS | Real PeTTa, 18 main cycles, separate 2-cycle main-process restart |
| Revision, exact replay and rebuild | PASS on authored fixtures | Zero measured state/score drift, no unrelated loss or unconditional-fact leakage in checks |
| Independent contextual graph and downstream query gain | BLOCKED_ANNOTATION | 0/200 independently reviewed messages; 0/100 sequences |
| Coreference component gain >=5 points | PASS | +7.14 points; adjusted interval [3.81, 11.64] points |
| Automatic relation component gain >=5 points | FAIL | +1.34 points over zero mapped-native baseline; interval [0.80, 2.05] points |
| Independent provisional reuse | BLOCKED_ANNOTATION | Mechanical controls pass; no independently labeled lexical identities |
| Late Chunking cost | PASS_FEWER_FORWARDS | 16 versus 2,084 isolated or 267 batched forwards |
| Late Chunking comparable task quality | INCONCLUSIVE | Prespecified 16-document cost cohort is below the 20-document quality minimum |
| Atom and predicate transfer | FAIL_COMPONENT, both | Adjusted lower bounds do not clear -0.05 MRR |
| Anytime attention | FAIL in authored cohort | Graph and FIFO both need 53 stage operations |
| Independent PLN utility | BLOCKED_ANNOTATION | Nonneutral native mechanics demonstrated; no independent downstream gold |
| Calibrated posterior, persistent concept transfer, local pretrained coreference | UNAVAILABLE | Necessary labels or pinned resolver assets absent |
| Higher-dimensional expansion | NOT_ADMITTED | Exact 1k/5k cells complete; no larger grid required |

The [cell registry](cycle-10-cell-registry.json) retains exact gate values and
denominators. Paired source-cluster intervals use 2,000 replicates, seed 10,
Bonferroni family eight for component contrasts and 24 for transfer; full semantic
gates retain family six. Passing a gain gate requires a mean gain of at least
five points and a positive adjusted lower bound. It does not imply useful absolute
quality. No calibrated probabilities were fitted from the unused 16-document
calibration split; [the calibration lock](cycle-10-calibration-lock.json) is explicit.

## Native cognition, recovery and contextual evidence

One native `&iter-perception` remains authoritative. The existing typed socket
bridge exposes bounded contextual data to ordinary transformations and tools;
the agent's executable `&self` receives no unconditional copies of source claims.
SQLite holds ingress, leases and the persisted fairness cursor, not a second
semantic graph. Native queries are bounded scans, with no scalability claim.

The [actual agent receipt](cycle-10-agent-receipt.json) records 18 main/model/tool
cycles, 18 requests containing native context, three original channel messages,
source stamps, native path queries, refinement and response construction. Alice's
ownership correction changes the owner while preserving the overheat and visit
claims. Bob's later correction cannot withdraw Alice's support. It exits normally
with code zero after 154.55 s on the shared host. Responses and decisions come
from a deterministic loopback mock; this establishes real control flow, not live
generative quality or sender authentication.

A [separate main-process restart](cycle-10-main-restart-receipt.json) loads 28 saved
experience messages, performs two actual main cycles and native tool queries,
preserves the native state, and exits zero. The native owner is separately
restarted and checked for exact recovery. Budget suspension/resume, cancellation,
atomic updates, interrupted durable intents, replay, invalid contracts and
immutable-identity conflicts are regression tested. Cancellation remains
cooperative between operations, as in Cycle 9.

The [authored scenarios](cycle-10-scenarios.json) retain stage-level atom deltas,
native queries, source-scoped withdrawal and historical assertions. Exact replay
has 865 atoms and 865 unique atoms; state and raw-score drift are zero. On eight
authored timing repetitions, median incremental correction is 0.0920 s versus
0.2158 s for recomputing the two-message prefix plus update. Both exclude runtime
startup and neural encoding. These are mechanics measurements, not population
error-rate or latency guarantees. The registry gives an illustrative one-case
Wilson upper bound of 79.35% for zero sender-isolation errors; authored fixtures
are not an IID population sample.

Provisional no-creation/always-create/alias/contextual controls produce 0/2/1/1
concepts for the repeated authored `zorbulator` example. The bank/loan versus
bank/river fixture retains two provisional identities, and equal names in separate
discourses remain separate. Withdrawn occurrences retain history. These checks
do not establish general synonym, homonym, false-merge or false-split rates.
Existing completed Cycle 9 messages are not automatically reprocessed: this
cycle does not claim journal migration or retroactive reinterpretation.

## Independent component cohort and annotation integrity

The new Re-DocRED split contains 128 train, 16 unused calibration, 24 development
and 48 final sources. Source IDs and normalized/near-duplicate contexts exposed
in earlier cycles are excluded. This does not establish absence from pretrained
model training data. The [data lock](cycle-10-data-lock.json) records source
revision, exclusions and hashes; raw licensed text and labels remain outside Git.

Final set-valued denominators are **1,199 exact mention spans, 606 coreference
pairs and 1,677 directed relation triples**. All 576 native graph cells complete
without failed inputs. There are also 720 chunk cells, 192 relation cells, 192
coreference-oracle cells and 30 transfer treatment cells. The human annotations
cover entities and relations, not attribution, temporal scope, correction,
lexical identity reliability or independent downstream question answering.

A post-final [annotation audit](cycle-10-annotation-audit.json) found 23 repeated
occurrence/entity entries and one source assigning an identical exact span to
multiple entities. Frozen primary results are retained. The audit separately
deduplicates occurrence/entity entries and excludes that source from partition
metrics and unique-mention transfer sensitivity. It makes no model or threshold
change. Primary graph pair metrics already use sets; raw recognition/atom-transfer
query entries are not all distinct mentions. Valid-partition cluster results and
unique-occurrence sensitivity results below are explicitly post-final diagnostics.

## Chunks, native graphs and coreference

At matched budget 64, candidate mention-span macro F1 is 0.40320 for syntax,
0.40598 for hierarchy, **0.43183 for ranking**, 0.42138 for redundancy selection
and 0.00419 for fixed windows. Ranking at 32/96 gives 0.60477/0.34449; these are
reported controls, not a post-final switch from the locked budget 64. Every
policy's precision/recall, proposal count, nesting and measured time remain in
[chunk results](cycle-10-chunk-results.json). Nesting is not treated as duplication.
These are entity-span diagnostics, not full semantic coverage.

Native construction adds argument head occurrences, so its span denominator
differs from proposal-only scoring. The matched Cycle 9 algorithm uses budget 64;
the separate 96-span control preserves its original configuration.

| Native arm | Mention macro F1 | Coreference macro F1 | Coreference TP / predicted / gold |
|---|---:|---:|---:|
| Frozen Cycle 9, budget 64 | 0.31645 | 0.00000 | 0 / 1,535 / 606 |
| Frozen Cycle 9, original budget 96 | 0.31052 | 0.00053 | 1 / 1,838 / 606 |
| Ranked chunks only | 0.34114 | 0.00000 | 0 / 1,671 / 606 |
| Recognition or provisional discovery | 0.33324 | 0.00000 | 0 / 1,671 / 606 |
| Contextual coreference | 0.33324 | 0.07137 | 144 / 2,217 / 606 |
| Plus feedback or attention/PLN | 0.33324 | 0.07137 | 144 / 2,217 / 606 |
| Gold spans | 1.00000 | 0.35867 | 169 / 206 / 606 |
| Gold referents, automatic mentions | 0.33324 | 0.29037 | 462 / 1,836 / 606 |
| Full gold atoms | 1.00000 | 0.97917 | 606 / 606 / 606 |

Ranked native spans gain 2.47 points, adjusted interval [0.26, 5.04]. Contextual
coreference micro F1 is 0.10202, precision 0.06495 and recall 0.23762. Its positive
macro gain does not resolve the many unmatched or incorrect predictions. Gold
coreference macro F1 is below one because the frozen convention scores the one
empty-positive document as zero. Full counts, contrasts and oracle substitutions
are in [component results](cycle-10-component-results.json).

The bounded antecedent oracle isolates additional limitations: gold mentions give
605/606 recovered pairs and 288/289 candidate hits; automatic mentions give
383/606 recovered pairs and 183/221 hits. No-link controls predict no pairs.
The antecedent bound is 32. [Coreference results](cycle-10-coreference-results.json)
retain missing mentions and unmatched endpoints. No pinned local learned resolver
was available for a comparable cell.

The unique-occurrence recognition audit has 287 eligible antecedent queries,
286 candidate hits, and lexical/native/graph/fused top-one counts of
231/256/242/266. Their MRRs are 0.84844/0.92246/0.88349/0.94972. These candidate
rankings do not themselves merge referents. Raw frozen annotation-entry retrieval
had 312 entries and is retained in the original metrics. On 47 valid gold
partitions, baseline versus contextual MUC/B-cubed/CEAF-e F1 is
0.00000/0.86204/0.79736 versus 0.31535/0.88976/0.84400. Cluster scores use the gold
mention universe with missing mentions as singletons; they are not substitutes
for the much weaker end-to-end pair results.

![Component quality](cycle-10-component-quality.png)

## Relations and predicate grounding

Relation proposals use 398 direction-sensitive features from the same contextual
encoding: ordered endpoint pools, difference, product, intervening/head pools,
distance and parser roles. Candidate generation is bounded to 256 ordered pairs
per document and eight neighboring endpoints. Prototypes and the selected linear
classifier share 1,987 positive training pairs across 88 classes. No missing
annotation is manufactured into a negative, and no score is a probability.

| Endpoints and scorer | Macro F1 | Positive-only macro F1 | TP / predicted / gold | Candidate-covered gold |
|---|---:|---:|---:|---:|
| Gold, prototype | 0.03783 | 0.20909 | 208 / 9,772 / 1,677 | 1,115 |
| Gold, linear | 0.07097 | 0.35521 | 351 / 9,772 / 1,677 | 1,115 |
| Automatic, prototype | 0.00787 | 0.20608 | 57 / 12,222 / 1,677 | 288 |
| Automatic, linear | 0.01339 | 0.32943 | 96 / 12,211 / 1,677 | 288 |

Automatic candidate coverage is only 17.17%. The gold-endpoint linear result
isolates classification; the automatic result determines the failed end-to-end
gate. Unmatched endpoints remain in the precision denominator. Prediction counts
deduplicate candidate triples, while generated pair entries total 9,794 for gold
and 12,288 for automatic endpoints. Precision is annotation-relative: unannotated
predictions are unverified, not certified falsehoods. See [relation results](cycle-10-relation-results.json).

The explicit English mapping supports possessed-to-owner P127 and brother/sister
P3373 only, covering **3/1,677** annotated relations and obtaining zero native
mapped hits. Unsupported predicates stay unmapped. Gold relation substitution
with automatic endpoints reaches macro F1 0.63759; full gold atoms reach 1.0.
Actual native gold-atom joins answer 708/708 generated paths, but these paths are
constructed from supplied gold and cannot establish independent query accuracy
or PLN utility. Production relation embeddings create native proposals with
UNKNOWN alternatives, not facts or independent supporting evidence.

## Exact-contract cross-model alignment

Separate atom and relation maps use independent BGE-M3 and mxbai layer-24
contracts: pinned model/tokenizer revisions, FP32 CPU, explicit 512/64 windows,
normalized contextual pooling. Atom width is 1,024; relation width is 398.
The [encoder lock](cycle-10-encoder-lock.json) and measured
[5k admission](cycle-10-alignment-admission.json) reject incompatible old layer-12
maps. Exactly 1,000 and 5,000 training pairs are fitted from 7,825 available atom
and 26,852 relation pairs. Development selected 5k Procrustes for atoms and 5k
spectral conditioning for relations before final labels.

| Method | Atom MRR, 1k | Atom MRR, 5k | Relation MRR, 1k | Relation MRR, 5k |
|---|---:|---:|---:|---:|
| Target native | 0.90903 | 0.90903 | 0.30160 | 0.30160 |
| Identity | 0.00507 | 0.00507 | 0.04346 | 0.04346 |
| Procrustes | 0.48113 | 0.73104 | 0.12632 | 0.21301 |
| Ridge | 0.23377 | 0.57318 | 0.14838 | 0.18240 |
| Spectral | 0.48701 | 0.62313 | 0.08537 | 0.22493 |
| Shuffled pairs | 0.00609 | 0.01038 | 0.06929 | 0.05864 |
| Random rotation | 0.00585 | 0.00585 | 0.04947 | 0.04947 |

Selected atom source-cluster MRR difference is -0.17397, adjusted interval
[-0.27620, -0.07025]; relation difference is -0.06640, interval
[-0.15466, 0.02123]. Neither lower bound clears -0.05. Atom recall@8 falls from
0.98077 to 0.88462; relation recall@8 falls from 0.56416 to 0.39538. Primary atom
queries are 312 annotation entries across 47 groups; relation queries are 865
positive predicate candidates across 48 groups. These are contextual entity and
predicate retrieval diagnostics, not dictionary retrieval or persistent-concept
transfer. Mean query-weighted MRR and source-weighted contrasts need not subtract
to the same number. [1k](cycle-10-alignment-1000-results.json) and
[5k results](cycle-10-alignment-5000-results.json) preserve every control.

The post-final unique-occurrence sensitivity audit has 287 queries across 46
groups: target-native MRR 0.90730 versus transferred 0.72651, adjusted difference
interval [-0.27727, -0.06201]. It preserves the failed-transfer conclusion.
Transferred queries use zero target query encodings; separately counted native
controls still require target encoding. No persistent-concept result is fabricated.

![Cross-model transfer](cycle-10-transfer-quality.png)

## Contextual encoding cost and representation checks

The first 16 final documents in frozen order use the same 2,084 endpoint and
auxiliary relation pools in all three cost arms. The linear scorer remains fixed.

| BGE encoding | Forwards | Encoded sequences | Tokens | Warm measured seconds |
|---|---:|---:|---:|---:|
| Full-context pooling | 16 | 16 | 4,574 | 16.91 |
| Isolated spans | 2,084 | 2,084 | 76,202 | 490.40 |
| Isolated spans, batch eight | 267 | 2,084 | 76,202 | 245.22 |

On 292 annotated positive pairs, contextual top-one is 113/292 and isolated
86/292. The paired source-mean gain is 0.11009, but only 16 groups are available,
below the locked quality minimum, so no quality-acceptance claim follows. The
scorer was trained on contextual features; this is not a matched retraining
comparison. Contextual and isolated representations differ substantially
(document-mean cosine range 0.6490–0.8305). Fewer forwards do not mean identical
representations. Fixed arm order and unrelated host CPU work limit wall-time
generalization.

Fresh contextual arrays match cached arrays exactly. Isolated batch drift peaks
at 8.15e-6. Both independent encoders pass prefix/suffix influence, target-switch,
Unicode/component alignment, explicit long-window, padding and orthogonal-Gram
checks. BGE/mxbai padding drift is 6.80e-6/2.91e-6 under the locked 1e-5 tolerance;
the FP64 rotation Gram error is 1.34e-15. An actual native `RelationEncoder`
attachment adds candidate/UNKNOWN proposals without fact support.
[Neural results](cycle-10-neural-results.json) retain exact receipts.

The complete final cost job, including both encoders' controls and native
attachment, uses 2,394 forwards and 158,990 tokens over 793.88 supervised seconds.
Separate 48-document final encoding uses 50 BGE and 49 mxbai forwards with
13,363/11,057 tokens. These counts are separate workloads, not a single 16-forward
claim for the whole research cycle.

## Attention and actual PLN

| Scheduler | Operations until all authored queries | Seconds until all queries |
|---|---:|---:|
| FIFO | 53 | 1.4440 |
| Local salience | 53 | 1.5053 |
| Native graph spreading | 53 | 1.4410 |
| Authored oracle priorities | 18 | 0.6320 |

All schedulers finish 12 messages in 60 stage operations. Graph spreading's
roughly 0.2% timing difference is not a 25% saving; there is no operation gain.
The native adapter nevertheless enforces two hops, fanout eight, 64 active nodes,
max-path aggregation, context locality, decay and FIFO every fourth dispatch.
Activation adds no independent support, and withdrawn claims cease contributing.

[Actual PLN results](cycle-10-reasoning-results.json) compare direct lookup,
deterministic rules and pinned PLN on identical authored observations. Two of six
event queries are informative; the nonneutral two-step inference has strength
0.65712 and confidence 0.648 from authored observation/rule constants. These are
PLN truth values, not candidate posteriors. Withdrawal matches full rebuild and
provenance retains the original observation. The question “Did the engine
overheat?” produces no event: six event queries come from five of six texts,
including two events in the contradiction fixture. This coverage miss is retained.
The independent component corpus has no informative overheating inference cohort,
so unchanged graph scores cannot support an inference-utility claim.

![Costs and authored scheduling](cycle-10-cost-quality.png)

## Verification, failures, resources and publication

The reproduced baseline passes **245 tests in 103.38 s**. A fresh detached
checkout at the selection commit passes **271 tests in 187.47 s**. It reuses
verified weights, installed dependencies and the clean pinned native runtime;
no fresh OS/environment installation is claimed. [Validation](cycle-10-validation.json)
verifies all 67 frozen source hashes and checks atomic native visibility for 16
concurrent deltas from four threads. [Selected refits and rebuilt corpus](cycle-10-numeric-verification.json)
have zero numeric drift and identical corpus/label/manifest hashes.
[Cache-disabled inference](cycle-10-inference-verification.json) from the fresh
checkout reproduces both encoders' control arrays and native relation candidates
with zero measured drift. The fresh actual main loop and native replay/rebuild
checks also pass. No production source changes follow the final lock.

There are **43 completed and three failed supervised jobs**. The
[failure census](cycle-10-failure-census.json) preserves both early main harness
path/import failures and a provisional-reuse regression caused by parser governor
lemma variation; all were fixed before the final lock. Another job completed its
interaction assertions but forced signal shutdown crashed SWI/Janus with exit
139. It is not accepted as a clean shutdown; later bounded main runs and the
restart exit normally. An initial development relation diagnostic omitted
unmatched endpoint predictions; it was corrected before final evaluation, with
both outputs retained. The selected positive-only classification criterion was
unchanged. Post-final annotation duplication and the missing question event are
also disclosed, without replacing frozen primary results.

The [resource registry](cycle-10-resources.json) retains every command, deadline,
exit status and monitor count. The original 4-hour primary and 8-hour numerical
windows start at 2026-12-10 13:45:27 UTC and expire at 17:45:27/21:45:27. They were
not reset. All supervised work finishes by 14:33:09. Across 3,517 healthy samples,
peak aggregate registered RSS is **7,934,840,832 bytes (7.39 GiB)**, peak sampled
new-root artifacts **1,642,684,416 bytes (1.53 GiB)**, minimum free disk
**41,005,891,584 bytes (38.19 GiB)** and maximum monitor gap **1.281 s**. Limits
are 16 GiB RSS, 6 GiB new artifacts, at least 20 GiB free disk and a five-second
gap. Summed job wall time is 3,817.08 s and includes overlapping jobs; it is not
whole-host CPU time. Metadata export, hash and array-equality publication audits
are outside the child supervisor. Paid API/GPU spend is zero.

The [artifact manifest](cycle-10-artifacts.json) hashes 6,948 retained private
artifacts totaling 1,625,507,651 bytes, excluding git internals, bytecode, symlinks
and the later publication receipt. Raw licensed text, weights, credentials and
large caches stay outside Git. Plots are also supplied as SVG/PDF with the same
basenames. Publication targets verified `fork/research/semantic-perception` on
`machieke/iter`, without force; the post-commit private receipt records agreement
of local HEAD, remote Git and GitHub API SHAs and a clean working tree.

The next evidence needed is independently reviewed contextual correction/scope
gold, audited unique mention identities, better automatic endpoint coverage and
precision, and held-out reliability labels for UNKNOWN/calibration. Transfer
requires stronger functional alignment before substitution for native encoders.
The current results do not justify enabling autonomous grounding or expanding
permanent ontology discovery.
