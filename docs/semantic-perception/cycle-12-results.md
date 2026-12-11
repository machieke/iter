# Cycle 12 — high-recall registration and lazy native grounding

Cycle 12 makes unresolved source occurrences available to the actual Iter agent
before embedding or interpretation. On fresh component data, native mention
coverage and tentative identity improve enough to pass their preregistered gates.
Relation discovery does not improve. More registered arguments do not reliably
become correct event roles. Defaults, permanent ontology promotion and irreversible
identity merging remain off.

The implementation and selection were frozen at
`d519fd5dc32901759bdb1d48f93725f24bd1af39` before final labels were opened.
The baseline is `bdf450bccc3195ab92f897ba63ddc821fe6a6927`.
See the [protocol](cycle-12-protocol.md), [selection](cycle-12-selection.json),
[architecture audit](cycle-12-architecture-audit.md),
[atom contract](cycle-12-atom-contract.md),
[package matrix](cycle-12-package-matrix.md) and
[reproduction guide](cycle-12-reproduction.md).

## What now runs

The opt-in worker registers a bounded high-recall lattice in native PeTTa, then
resumes representation, candidate retrieval, identity hypotheses, event
composition, document-relation proposals and inference independently. Native
Work and Refinement atoms own progress. SQLite retains ingress and leases only.
Source/context version guards reject stale publication atomically; cancellation,
re-entry, targeted correction and withdrawn-support tombstones preserve history.
Token-state and derived-vector caches are bounded; historical storage is not.

Registered occurrences need no embedding, referent or fact. Native tools retrieve
unresolved occurrences and request refinement. Local events become scoped
Relation/Proposition/Assertion expressions; document pairs remain UNKNOWN proposals
until evidence warrants interpretation. The component relation classifier is an
explicit cached diagnostic, not an installed factual predicate generator.

The fresh detached checkout passes **330 tests**. The baseline separately passed
304. Actual `iter.metta !(main)` completed 16 scripted cycles, querying registration
before interpretation, refining, querying frames/PLN and preserving the original
channel text. Local scripted transport proves control flow only. The first fresh
main attempt exceeded the existing five-second tool deadline under concurrent
load; unchanged code passed after the other numerical jobs completed. This is a
real integration latency limitation, not an erased failure.

Fresh authored scenarios verify exact journal restart, semantic recomputation,
correction of agent/patient/time/polarity/attribution/modality, sender isolation,
replay and unrelated-claim preservation. Independent recomputation excludes only
Delta hashes and OPERATION_COST timing telemetry; journal restart includes every
atom. An additional authored ownership probe verifies explicit source-authorized
revision, duplicate support suppression, negative observation retention and
withdrawal without resurrection. It changed only its expected predicate name
(`owns`) after an initial fixture failure; implementation and selection stayed
frozen. See [native receipts](cycle-12-scenarios.json),
[main](cycle-12-main-receipt.json), [restart](cycle-12-main-restart-receipt.json),
[additional probe](cycle-12-additional-native-receipt.json) and
[failure census](cycle-12-failure-census.json).

## Fresh component results

Re-DocRED contributes 256/24/32/48 train/calibration/development/final documents.
UP English EWT contributes 256/24/48/96 sentences, with **81 final source groups**.
All prior exposed source groups and normalized/near-duplicate contexts were
excluded; ambiguous exact-span identities were quarantined and duplicate mention
identities removed before locking. UP labels are dependency heads, not full-span
gold. Final failures stay in denominators. Source disjointness does not rule out
model pretraining overlap. Independent contextual gold remains **0/200 messages
and 0/100 sequences**.

Development selected high-recall registration at cap 512, lexical tentative
binding with antecedent bound 16, and ranked document candidates at cap 256.
Final controls do not replace these choices. Intervals below are paired source
bootstrap intervals with 10,000 replicates, seed 12, family size eight.

| Primary component contrast | Frozen matched baseline | Selected | Adjusted difference interval | Gate |
|---|---:|---:|---:|---|
| Native mention macro recall | 46.88% | 88.52% | +32.70 to +51.61 points | PASS |
| Native argument-head recall, source-group mean difference | — | +16.10 points | +10.91 to +22.04 points | PASS noninferiority |
| Identity macro pair F1 | 5.04% | 17.39% | +7.35 to +17.50 points | PASS component |
| Relation candidate macro recall | 19.91% | 19.91% | 0 to 0 points | FAIL improvement |
| Relation macro F1 | 1.72% | 1.72% | 0 to 0 points | FAIL improvement |

![Native coverage on fresh component cohorts](cycle-12-figures/coverage.svg)

The mention result includes **1,110/1,251 unique gold mentions**, versus 540/1,251
for the frozen native lattice. But macro mention precision falls from **22.94%
to 17.22%**, and F1 from **30.07% to 28.60%**. The lattice supplies more useful
candidates alongside more noise; it is not a precision improvement. Quota and
union registration each reach 79.76% macro recall. UP native registration reaches
524/525 distinct gold argument heads, versus 430/525; sentence macro recalls are
97.86% and 81.96%. Grouped confidence intervals weight source groups, explaining
the small difference from sentence-weighted means.

Selected identity micro precision rises from **7.10% to 14.89%**, recall from
4.72% to 32.88%. All automatic controls use the same registered native universe.
The learned-resolver arm reaches 24.32% precision with 13.21% recall; deferred/fused
reach 15.29% precision with 14.42% recall. Neither makes reliable permanent linking
appropriate. Gold-mention substitution with automatic ranking reaches 97.75%
precision and 52.30% macro F1; bounded gold-candidate selection reaches 52.37%
macro F1. These are distinct interventions, not automatic results. Tentative
links target local referents without following uncertain chains, so they are not
a transitive clustering oracle. Conventional MUC/B3/CEAF-e scores are secondary
on the gold-mention universe with missing mentions retained as singletons; primary
pair metrics count all outputs. Annotation-relative precision is not a calibrated
false-link probability on independently labeled contextual negatives.

Ranked relation proposals recover **292/1,663 gold document relations** from
12,288 ordered candidates. The union recovers 208, semantic neighbors 119,
cross-sentence lexical links 32 and local frames 29. Union macro candidate recall
is 14.24%, below ranked's 19.91%; its relation F1 is 1.10%. A gold-endpoint arm still
has bounded pair admission and reaches 73.27% macro candidate recall, with 6.97%
linear predicate F1. Prototype and linear classifiers train on the same 3,734
annotated positive pairs across 93 predicate classes. Missing annotations are
unverified, not certified negatives. Production does not force these predictions
into assertions. The candidate fixes and superseded development runs are recorded
in the [amendment](cycle-12-candidate-amendment.json).

Higher argument registration recall also does not guarantee better composition.
On the 96 UP sentences, lazy composition argument-head F1 is **40.02%**, better
than Cycle 10's matched 33.83%, but worse than the frozen Cycle 11 compositional
pipeline's **46.50%**. Role-label F1 is 31.05% versus 34.99% for frozen composition;
event-grouping F1 is 14.71% versus 15.57%. The implementation keeps occurrence-local
referents in composed arguments; tentative identity links are not propagated as
unconditional equality. The next cycle must close this coverage-to-composition gap.

[Coverage, precision and loss records](cycle-12-registration-results.json),
[identity metrics](cycle-12-identity-results.json),
[retrieval diagnostics](cycle-12-identity-diagnostics.json),
[relation metrics](cycle-12-relation-results.json),
[role metrics](cycle-12-role-results.json) and
[primary intervals](cycle-12-primary-contrasts.json) expose complete denominators.

## Encoding, attention and evidence

On the fixed 24-document final cohort (3,260 matched target pools), contextual
encoding uses **25 forwards / 24.20 seconds**, isolated encoding **3,260 /
807.05 seconds**, and batch-8 isolated encoding **418 / 465.85 seconds**. One
source requires two contextual windows. These are warm encoding/pooling times;
the supervised 1,336.45-second job also includes loading, controls and validation.
Contextual tokens are 6,410 versus 132,797 isolated tokens. Split lazy pooling
adds no forwards and exactly matches one-shot pooling.

The fixed contextual-trained positive predicate scorer gets **201/439** correct
with contextual vectors versus **102/439** with isolated vectors. The mean paired
source accuracy gain is **23.22 points**, adjusted interval **+15.03 to +33.20**.
The Late Chunking gate therefore **passes for this component, fixed-scorer
comparison**. Isolated representations were not retrained; this is not full
semantic equivalence. All 24 sources complete, cache-disabled vector drift is
zero, and original ContextEncoder comparison drift is zero. Padding drift is
6.79e-6 (locked tolerance 1e-5); FP64 orthogonal Gram drift is 1.33e-15.
Unicode, discontinuity, overlapping windows and both prefix/suffix influence are
retained. See [neural results](cycle-12-neural-results.json).

No new alignment map was trained or selected. BGE's carrier/pooling contract is
preserved, and Cycle 11's failed transfer results remain historical diagnostics.
No cross-model quality improvement is claimed in this cycle.

In the authored scheduling workload, all high-recall policies register 30
occurrences and complete 116 operations. FIFO first retrieves a target frame at
4.73 seconds; task-directed priority at 0.45 seconds. Normalized authored utility
area rises from .232 to .908. Total time rises from 6.19 to 7.03 seconds and native
queries from 2,581 to 2,928. There are 110 matched time points within 5% tolerance.
These are fixed-order shared-host mechanics with a reused parser and live native
store; process bootstrap is outside the curve. The supplied oracle prioritizes
known target triggers and is not an optimum. The independent anytime gate stays
**BLOCKED**, regardless of this early-answer improvement. The frozen eager
pipeline takes .87 seconds on its different universe; there is no universal
latency win over that baseline.

![Authored anytime utility against measured cost](cycle-12-figures/anytime.svg)

Active/passive and repair/fix authored paraphrases produce equal normalized graphs.
The nominalized sentence includes an additional “ended” event and does not pass
strict whole-graph equivalence. Role reversal, negation, modality, time and
reported speech remain distinct in all five contrast fixtures. Jaguar alternatives
remain tentative; delayed context does not establish calibrated disambiguation.

Actual PeTTa PLN returns strength .65712, confidence .648 and the two rule stamps
plus the source-observation stamp in the overheat fixture. Repeated inference adds
no independent Support. Empty-prior, relevant, irrelevant and misleading-prior
conditions yield the same diagnostic result; schema and aliases remain present.
Negative observations are retained, while this diagnostic PLN path uses positive
premises. No independent improvement from contextual knowledge is demonstrated.
Truth values are not candidate probabilities. Full graph, downstream QA, selective
calibration and independent lazy utility gates remain blocked by missing gold.

## Growth, verification and resources

At 16,384 registered occurrences, the native store contains **120,488 atoms**, all
unique. The journal is about 26.7 MB. Cumulative insertion latency per 64-occurrence
batch is p50 .124 / p95 .156 / p99 .237 seconds; bounded readback is p50 .00238 /
p95 .00490 / p99 .00703 seconds. One 64-occurrence source invalidation takes .044
seconds. Sampled registered RSS is about 480 MB. All five growth sizes complete,
with exact restart/rebuild hashes. Eager versus 32-row lazy vector allocation is
67,108,992 versus 131,200 bytes; these are synthetic FP32 allocation controls,
not model-quality or real persisted-vector measurements. Evidence/history and
persistent view files remain append-only; archival is off. Per-source caps do
not bound total memory or establish constant-time access.

Fresh reconstruction matches all six corpus/label/manifest hashes. Independent
refits from the saved training features match every prototype/linear array with
zero drift. Fresh inference is separate from cached replay. The recorded Python,
packages, runtime and model assets were reused, not independently installed.

Across registered jobs, peak aggregate RSS is **6.45 GiB**,
peak monitored artifact storage **2.63 GiB**, minimum free disk
**30.39 GiB**, and maximum monitoring gap **1.34 seconds**.
There are no unhealthy samples. The original 4-hour neural / 8-hour numerical
deadlines were not reset; final inference finished at 16:17:55 UTC, before the
19:01:02 neural deadline. Paid API/GPU cost is **$0**; local CPU/electricity is
unpriced. The ledger counts **4,499 BGE forwards** including superseded
runs and controls, with FastCoref separately counted. Summed job seconds overlap;
this is not a whole-host profiler. Editing, metadata, hashing and publication
verification are outside child-job supervision. Model assets and the reused
environment are outside new-root artifact accounting.

All failed process attempts, superseded candidate runs, final cell failures and
resource samples are preserved. No semantic implementation or selection changed
after final access. No paid API/GPU, external private-data transmission, deployment
or master merge occurred. Raw licensed text, model weights, private journals and
large vector caches remain outside Git. See [validation](cycle-12-validation.json),
[resources](cycle-12-resources.json), [neural counts](cycle-12-neural-ledger.json),
[cell registry](cycle-12-cell-registry.json), [artifact manifest](cycle-12-artifact-manifest.json)
and [environment](cycle-12-environment.json).

The next research decision is to keep the high-recall registration mechanism
experimental, improve selection and argument composition without erasing
uncertainty, and obtain independent contextual identity/nonlink, scope, correction
and task-utility annotations. Relation candidate allocation and interpretation
need another measured cycle. Further ontology discovery remains deferred.
