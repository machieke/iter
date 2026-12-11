# Cycle 11 — Compositional atoms and contextual identity

Cycle 11 adds an opt-in event/role perception pipeline in the actual Iter agent.
Native insertion, ordinary main-loop queries, source-scoped correction, restart
and exact rebuild work. Independent component evidence is mixed: argument-head
and event-grouping extraction improve, but selective coreference and event-based
Re-DocRED relation coverage deteriorate. All four selected cross-model maps fail
their acceptance gates. Full contextual graph, downstream QA and calibration
remain unavailable. Experimental defaults and permanent promotion stay off.

The implementation and measurement code froze at
`d52db5c32cb6cc6b816c3fa8e26e1aaf2799ac02` before final-label access. The baseline
is `1098b17743a4d2c43808d3e31c5ec94d5fdb3e7a`. See the
[protocol](cycle-11-protocol.md), [selection](cycle-11-selection.json),
[architecture audit](cycle-11-architecture-audit.md),
[atom contract](cycle-11-atom-contract.md) and
[work-package matrix](cycle-11-package-matrix.md).

## Population and interpretation

Re-DocRED uses 512 training, 16 reserved calibration, 24 development and 48 final
documents, excluding previously exposed sources and near duplicates. Duplicate
mention annotations were removed before locking; ambiguous exact-span identities
were excluded. Training encoded 509/512 documents; three tokenizer coverage
failures remain explicit. All 48 final documents encoded successfully. Every
relation scorer uses the same 7,348 available annotated-positive training pairs.

UP English EWT supplies 256/16/48/96 sentences across training/calibration/
development/final. Final evaluation has 77 source documents, 299 predicate
triggers and 588 argument-head/role labels. These are English PropBank annotations
converted to dependency heads, not full argument spans. Native Agent/Patient
mappings to ARG0/ARG1 are approximate and sense-dependent. The corpus builder
records malformed/misaligned source exclusions. [Component lock](cycle-11-component-data-lock.json),
[role lock](cycle-11-role-data-lock.json), [reproduction and licenses](cycle-11-reproduction.md).

Independent full contextual gold remains **0/200 reviewed messages and 0/100
sequences**. Public component gold and authored fixtures do not replace it.
Pretraining overlap remains unknown. Different final populations prevent treating
these numbers as longitudinal improvements over earlier cycle reports.

Paired source-cluster intervals use 2,000 bootstrap replicates, seed 11, and
family eight for primary component contrasts. Role intervals weight source
documents, whereas the table's macro F1 weights sentences. Transfer intervals use
the pre-final expanded family 240. Their extreme tails have coarse Monte Carlo
resolution at 2,000 replicates; no transfer acceptance rests on a claimed precise
tail. Additional ablation intervals are diagnostics, not extra confirmatory wins.

## Chunks, roles and identity

Development selected role-aware spans at budget 64. Trigger and argument heads
consume that budget, rather than being added free. This improves role coverage
while losing entity mentions; the matched 32/64/96 comparisons retain all methods.
[Chunk metrics](cycle-11-chunk-results.json), [role metrics](cycle-11-role-results.json).

| UP final metric | Frozen baseline macro F1 | Composition macro F1 | Adjusted source-cluster gain interval |
| --- | ---: | ---: | ---: |
| Trigger | .6691 | .7213 | [−.0030, .1519] |
| Argument head | .4267 | .4951 | [.0124, .1532] |
| Role label | .3667 | .4206 | [−.0033, .1456] |
| Event grouping | .0947 | .1527 | [.0073, .1254] |

Argument-head and grouping intervals support component gains. Trigger and role
point estimates improve, but their adjusted intervals include zero. Composition
recovers 237/588 argument heads and 197/588 role labels; absolute coverage remains
limited. The complete gold-head/label oracle reaches role macro F1 .9214, not 1:
external-head/native conversion limits remain visible. No full semantic graph
gain is inferred from this benchmark.

| Re-DocRED coreference | Pair macro F1 | Micro precision | Micro recall | Correct / predicted / gold pairs |
| --- | ---: | ---: | ---: | ---: |
| Frozen Cycle 10 | .08674 | .07209 | .31570 | 179 / 2,483 / 567 |
| Selected strict composition | .05188 | .05199 | .05291 | 30 / 577 / 567 |
| Pinned FastCoref, 64 mentions | .13311 | .10727 | .32275 | 183 / 1,706 / 567 |

Neither strict nor balanced policy met the development precision/recall constraint;
the preregistered strict fallback was retained. It also fails the final coreference
gate. FastCoref is a separately admitted comparison, not a post-final replacement
for the selected pipeline. Tentative links, occurrence-local identities and NIL
alternatives remain reversible; no permanent identity union is performed.
[Native metrics](cycle-11-component-results.json), [candidate oracles](cycle-11-coreference-results.json),
[learned comparison](cycle-11-learned-coreference-results.json).

A separately labeled **post-final native retrieval audit** reads actual References,
Hypotheses and active named-role bindings. Of 1,294 unique gold mentions, 836 are
missing from the selected native mention set; 206/313 antecedent queries miss an
eligible bounded candidate. Contextual and fused MRR are .3403 over all antecedent
queries, with recall@8 .3419; native-graph MRR is .3333. Good ranking on the small
eligible subset cannot repair these omissions. NIL accuracy remains poor. This
audit changes no selection or primary gate. The original structural ranking
diagnostic uses a dependency proxy and is kept separately.
[Native audit](cycle-11-native-recognition-audit.json),
[original recognition and coverage-risk curves](cycle-11-recognition-results.json).

## Relationship existence and grounding

The selected positive classifier remains frozen398 linear. With gold endpoints,
its conditional positive macro F1 is .4380, versus .3686 for simple256 and .3678
for trigger338. Gold-endpoint end-to-end relation F1 is only .07469. Conditional
classification performance must not be confused with finding relations in text.

| Final candidate/scorer arm | Relation macro F1 | Covered / gold relations | Predicted triples |
| --- | ---: | ---: | ---: |
| Frozen ranked pairs + frozen398 linear | .02135 | 325 / 1,829 | 12,205 |
| Role spans + frozen398 linear pairs | .01536 | 229 / 1,829 | 12,188 |
| Role/event candidates + trigger338 linear | .00047 | 7 / 1,829 | 2,330 |
| Existence-filtered role pairs + trigger338 | .00062 | 7 / 1,829 | 1,768 |
| Event candidates + gold predicate | .01496 | 7 / 1,829 | 7 |

The event candidate and end-to-end relation gates fail. Shared local parser frames
do not cover this document-level relation benchmark: only 7 annotated relations
survive, so even gold predicate substitution cannot recover the missing candidates.
The fixed event comparison uses trigger338; selected frozen398 attachment is
validated natively in authored neural fixtures, not presented as an unmeasured
natural event/frozen-feature result. [All 1,008 relation cells](cycle-11-relation-results.json).

Existence states NONE, UNKNOWN and ABSTAIN are structural diagnostics. Unannotated
predictions remain unverified; they are not certified false statements or negative
training examples. Native proposals retain UNKNOWN alternatives and add no
independent support. No existence probability or posterior calibration is claimed.

## Contextual encoding and cross-model alignment

On the preregistered first 24 final documents, all modes encode the same 3,247
span/context pools with BGE-M3. Contextual encoding passes the component cost and
quality gate. The frozen contextual-trained predicate scorer gets 239/462
annotated positive pairs correct, versus 130/462 with isolated pools. The paired
source-mean accuracy difference is +.2164, with adjusted interval [.1155, .2975],
above the −.01 noninferiority margin. This evaluates that fixed scorer and positive
component task; it is not full semantic equivalence or an independently retrained
isolated-model comparison.

| Encoding mode | Forward calls | Encoded tokens | Encoder and pooling seconds |
| --- | ---: | ---: | ---: |
| Shared contextual windows | 24 | 5,999 | 26.47 |
| Isolated pools | 3,247 | 118,572 | 1,072.06 |
| Isolated pools, batch 8 | 416 | 118,572 | 480.29 |

Feature/scorer construction is outside the per-mode timer but included in the
1,618.39-second supervised job. Timings are from a shared CPU host. Re-encoding
the 24 contexts with caches disabled has maximum vector drift 0. Isolated versus
batch-8 FP32 vector drift reaches 1.25e-5; it is not claimed to be bit-identical.
Both encoders pass their separate padding, Unicode, context-sensitivity and
window controls; common orthogonal rotation has Gram drift 1.33e-15.
[Neural checks](cycle-11-neural-results.json), [locked gates](cycle-11-gates.json).

![Encoding and authored scheduling cost](cycle-11-cost-quality.png)

Both directions fit exactly 1k/5k/10k/25k atom and relation pairs, plus 50k relation
pairs. The locked training population has 31,229 distinct selected lattice
occurrences and 104,726 distinct ordered relation pairs; the two 50k atom cells
are explicitly blocked. These are occurrence observations, not that many unique
entity identities. No rows were duplicated to reach a target. All six map controls,
source means, ranks, conditioning, seeds and hashes are retained.
[Fit metadata](cycle-11-alignment-fits.json).

| Development-locked transfer | Size/method | Final mapped MRR | Target-native MRR | Gate |
| --- | --- | ---: | ---: | --- |
| BGE → Mixedbread atoms | 25k Procrustes | .72108 | .90201 | Fail |
| Mixedbread → BGE atoms | 25k spectral | .53778 | .87795 | Fail |
| BGE → Mixedbread relations | 50k spectral | .32712 | .36300 | Fail |
| Mixedbread → BGE relations | 50k spectral | .30476 | .38514 | Fail |

All selected maps miss native noninferiority and the secondary +.03 gate against
the locked unconditioned comparator. The closest relation point estimate is
within .05 of native, but its source-cluster interval does not establish
noninferiority. Tables report pooled-query MRR; intervals average source means.
Transferred queries use zero target query encodings; separately encoded native
controls and target reference galleries are charged. No event/concept or downstream
role-graph transfer score is invented. Common full-width orthogonal rotation
preserves within-space geometry; it does not improve native semantics.

![Component quality](cycle-11-component-quality.png)
![Transfer scaling](cycle-11-transfer-quality.png)

## Native mechanics, feedback and revision

The actual 18-cycle main loop and three-cycle restart pass, using deterministic
local model transport. Ordinary tools query native paths, event roles and
normalized structures; source text never becomes executable `&self` content.
Sender isolation, source ownership correction, explicit agent/patient/time/
polarity/attribution/modality revisions, history preservation, dependent withdrawal,
concurrent replay and budget resume are covered by native fixtures and tests.
Explicit targeted revision is not general natural-language correction resolution.

Active/passive repair and repaired/fixed normalize equally; role reversal, negation,
modality, time and attribution remain distinct. The nominalization example includes
an additional ended event, so strict whole-graph equivalence fails. Delayed Jaguar
evidence preserves animal/vehicle alternatives. Empty, frozen, relevant, irrelevant
and misleading knowledge remain separate authored controls, without extra support.
[Native scenario receipts](cycle-11-scenarios.json).

Post-lock authored predicate probes show that repeated/passive unfamiliar predicates
reuse a scoped provisional type, but same-signature bank homonyms collapse and
calibrate/tune synonyms remain separate. Alias and contextual predicate modes share
this limitation. The no-creation arm's equal UNKNOWN symbols are not successful
type recognition. Event occurrence IDs remain distinct and permanent promotion is
zero. This is diagnostic evidence, not independent sense gold.
[Predicate probes](cycle-11-predicate-probes.json).

FIFO, local, graph and event scheduling each need 53 stage operations to complete
the authored task paths. Event scheduling uses 2,037 native queries versus FIFO's
1,080 and takes 3.78 versus 1.81 measured seconds, including dispatch/traversal.
The supplied oracle priority needs 18 operations. There are zero encoder passes
in this scheduling workload; it does not measure neural scheduling utility.
The attention saving gate fails on this workload; independent task utility remains
blocked. Actual PLN executes six scoped queries, two informative, with authored
nonneutral truth constants. Lookup/rule/PLN and withdrawal/rebuild receipts are real;
those truth values are not candidate posteriors. [PLN results](cycle-11-reasoning-results.json).

## Verification, failures and decision

The fresh detached checkout passes **304 tests**. Both corpora reconstruct all six
locked hashes. Four selected cached refits reproduce all arrays with maximum
absolute drift **0**. Final cost controls freshly re-encode matched contexts from
that checkout with caches disabled. Dependencies and pinned weights were reused;
this is not an independent environment reinstall. Frozen production code remains
unchanged after final access. [Validation](cycle-11-validation.json),
[frozen-source check](cycle-11-frozen-validation.json).

Failures remain in the record: the original training interruption and three
rejected tokenizer inputs; an early ownership test; 14 development attention
cells with n-ary arguments; a corrected role-oracle readback diagnostic; a restart
output truncated by the existing tool cap; and a development alignment evaluation
launched before its fit receipt existed. The first fresh main run hit the unchanged
five-second tool timeout while concurrent jobs were active and subsequently crashed
on shutdown. An identical later run and restart passed. None of those failures
was overwritten or relabeled successful. [Failure census](cycle-11-failure-census.json).

All 81 registered jobs have terminated: 76 completed and five retained failed
attempts. Registered work spans **83.71 minutes**, from 12:24:49.920196 to
13:48:32.662560 UTC on 2026-12-11. The peak aggregate registered RSS is
**12.20 GiB**, peak new-root artifacts **4.51 GiB**, minimum free disk
**33.41 GiB**, and maximum monitoring gap **1.50 seconds**. These stay within the
locked limits without resetting deadlines. Summed overlapping job durations are
8,207.78 seconds, not elapsed wall time. Reused weights/environment and metadata,
plotting, hashing and publication work are outside that supervised resource scope.

The neural ledger records 5,029 measured BGE/Mixedbread forward calls and 74
FastCoref forwards. Two failed-source forwards are reconstructed separately from
pinned tokenization and execution order, rather than presented as retained
per-forward receipts. Paid API and GPU spend is **$0**; local CPU/electricity cost
is unpriced. The artifact manifest hashes 17,793 private files while keeping raw
licensed text, model weights, vectors and journals outside Git.
[Resource receipts](cycle-11-resources.json), [samples](cycle-11-resource-samples.jsonl),
[neural ledger](cycle-11-neural-ledger.json), [artifact hashes](cycle-11-artifact-manifest.json).

The next decision is to repair the entity-span/argument-head tradeoff and selective
identity policy, and obtain independent contextual scope/correction annotations.
Retain native representations while transfer quality remains unproven. Improve
event-to-relation coverage before expanding predicate discovery; provisional type
creation currently does not solve disambiguation. Keep experimental defaults,
permanent identity merges and ontology promotion disabled.
