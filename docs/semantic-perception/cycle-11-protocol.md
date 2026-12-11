# Cycle 11 preregistration

Baseline `1098b17743a4d2c43808d3e31c5ec94d5fdb3e7a`; publication is the verified
`fork/research/semantic-perception` on machieke/iter. All previous results remain
intact. The mandatory outcome is an opt-in native compositional perception loop;
research gains are not guaranteed. Experimental defaults and permanent promotion
remain disabled. No paid API/GPU, hosted model calls or private data transmission.

## Populations and annotation audit

Build a new Re-DocRED cohort, excluding Cycle 8/9/10 sources, all earlier exposed
normalized contexts and five-token Jaccard >=.8 duplicates. Deterministic SHA-256
order with namespace `cycle11-component` selects up to exactly 512 train, 16
calibration, 24 development and 48 final documents. If availability is lower,
record the deficit; no silently relabeled target size. Deduplicate identical
occurrence/entity entries before locking. Exclude documents assigning one exact
span to multiple entities; report exclusions. Source-disjointness does not rule
out pretrained-model exposure.

Admit the pinned public UP-1.0 English EWT component after license/source audit.
Its English roles originate in PropBank annotations converted onto dependency
heads; this is not independent full argument-span or contextual-graph gold.
Keep raw sources outside Git. Retain original train/dev/test separation and group
sentences by original document ID; reject cross-split document overlap and
normalized/near duplicates. Select 256 train, 16 calibration, 48 development and
96 final sentences, at most two per source document. Omit documented no-up/token
mismatch inputs and retain their counts. Original argument heads and external
ARG0/ARG1/etc. labels stay distinct from native Agent/Patient/etc. mappings.
Incomplete or unavailable annotations never become certified negatives.

Full independently reviewed contextual messages/sequences remain unavailable
(targets 200/100). Report BLOCKED_ANNOTATION, never substitute authored fixtures
or automatically generated labels. Public role/coreference/relation diagnostics
have their own scope. Gold data are sealed outside Git until implementation,
data/encoder, selection and calibration locks are committed. Development and
authored mechanics may guide fixes before the lock; no final-label selection.

## Native implementation and comparisons

Retain one actual PeTTa authority, immutable typed identities, transactions and
journal. Reuse Event/Proposition/Assertion/Support and typed ordered Arg expressions;
version compositional proposals and stage identity explicitly. Event occurrence
identity is separate from normalized structure. Candidate retrieval, tentative
links and identity commitment remain separate; no destructive unions. Preserve
NIL, unknown arguments, ambiguous alternatives, original text, source, temporal,
polarity, modality, attribution and quotation scope. Executable-looking input is
inert data. Any correction withdraws only matching source support/dependents.

Compare frozen Cycle 10 ranking, syntax, hierarchy and role-aware ranking at
32/64/96 proposals. Argument heads consume the same proposal budget; all emitted
native atoms and cheap lexical tokens are separately counted. Event candidates
cover verbs, selected nominalizations, adjectival states, copulas, possessives,
coordination, passives, embedded clauses and multiword triggers. Unknown agents
and ambiguous coordination/control parses remain unresolved. Keep n-ary roles
and nested proposition links. Evaluate trigger/argument-head/role/direction and
grouping metrics, exact and token-overlap mention spans, with gold trigger,
span, referent, role and candidate substitutions separated.

Identity controls: no-link, lexical, frozen Cycle 10, selective structural links
at strict/balanced operating points, and learned resolver only if a pinned legal
local asset exists. Ranking controls are lexical/contextual/graph/fused, include
all occurrences, missing spans, candidate misses and NIL cases. Candidate bound
32, role/event bound 32 per document, proposal cap 96, relation pair cap 256 and
neighborhood eight. Tentative links never become independent evidence. Existing
source-scoped ownership mechanics remain regression fixtures.

Relation comparisons: frozen pairwise prototype/linear with identical positive
supervision, trigger/role candidates, structural existence filtering and oracles.
NONE means explicit structural rejection in the diagnostic, UNKNOWN means a
supported candidate with unresolved predicate, and abstention means insufficient
evidence. Absent benchmark labels are unverified, not negative training examples.
Report positive-unlabeled annotation-relative precision and assumptions; no
calibrated existence posterior. Keep explicit Wikidata mapping coverage separate.

Native feedback controls: empty, frozen, relevant, irrelevant and misleading;
same authored inputs and costs. Query actual inserted atoms; compare normalized
structures up to scoped ID renaming, preserving direction/scope and distinct
event instances. Required nine scenario families include active/passive repair,
role reversal, delayed Jaguar disambiguation, attribution/denial, modal/negative/
question scope, selective ownership correction, novel predicates, same-name
entities/distinct events and cancellation/concurrent replay/crash recovery.

Attention controls: FIFO, local salience, frozen graph spreading, event-aware
priority and authored oracle. Charge scheduler feature/traversal, native queries,
worker time, operations and encoder passes. Retain context FIFO and global FIFO
every fourth dispatch across restarts. Two hops, fanout eight, 64 active nodes;
attention is not support. Actual PLN uses identical observations and informative
authored nonneutral rules for mechanics; independent query utility remains blocked
without independent labels. Real main-loop execution uses local scripted model
transport, with live generative quality explicitly unevaluated.

## Selection, statistics and gates

Select span policy by development role-head F1 at budget 64, breaking ties by
entity-span F1 then fixed order role/hierarchy/ranked/syntax. Select identity
operating point by development end-to-end pair F1 among points improving precision
with micro recall no more than .02 below frozen Cycle 10; if none qualifies,
retain strict selective policy and label the development constraint failure.
Select relation feature/scorer by annotated-positive macro F1 on identical
covered-positive supervision; no final threshold tuning. Calibration stays
UNAVAILABLE unless independent suitable labels are actually admitted; the public
positive-only corpora do not calibrate NONE/UNKNOWN or scope reliability.

Paired source-cluster bootstrap uses 2,000 replicates, seed 11, minimum 20 source
groups. Bonferroni families: eight primary component contrasts, six full semantic
gates, 48 transfer comparisons. Report micro/macro denominators and missing/failed
inputs. Empty-positive F1 is zero, including oracle cells; cluster metrics use
the documented mention universe. Authored zero-error fixtures get illustrative
Wilson bounds, never population-zero claims.

Lock gates before final: full contextual graph and independent query gains >=.05
with positive adjusted lower bound; coreference F1 gain >=.05, improved micro
precision and recall degradation <=.02; relation candidate coverage gain >=.15
and relation F1 gain >=.05; paraphrase equivalence improvement >=.05 and contrastive
accuracy degradation <=.01 (independent gate blocked if only authored cases).
Late Chunking task-quality noninferiority margin .01 with fewer forwards on the
first 24 final Re-DocRED sources; full pooling/encoding costs charged. Transfer
target-native noninferiority .05 MRR and secondary gain >=.03 versus strongest
development-locked unconditioned map; source-cluster intervals apply. Anytime
requires >=25% cost saving at quality margin .01 or >=.05 quality gain at matched
actual cost. Native insertion/query/main/correction/restart are mandatory.
Replay duplicates, unrelated loss and unconditional facts must be zero in named
fixtures; retained/rebuilt state exact and applicable numeric drift <=1e-10.
Uncalibrated raw scores and PLN truth values are never called posteriors.

## Encoders, alignment and resources

Reuse pinned BGE-M3 and mxbai layer-24 contracts, FP32 CPU, tokenizer-specific
positions, 512/64 windows, normalized FP64 mean accumulation. Record immutable
asset hashes before forwards. One full-context encoding per window supplies
endpoint/trigger/context pools; no marked-target re-encoding called Late Chunking.
Compare frozen 398D, simple 256D endpoint concat/difference/product, and trigger/
role-aware features under explicit dimensions and exact contracts.

Run a two-document inference pilot before admitting 512 training documents.
Reuse its exact outputs with checksum/contract checks. Fit atom and relation maps
separately at 1k/5k, then 10k/25k/50k only where distinct observation counts and
measured forecasts permit. Never duplicate rows to reach a target. Both directions
are conditional on resource forecasts. Record rank/conditioning, means, seeds,
FP64 transforms and hashes. Compare Procrustes/ridge/frozen spectral/identity/
shuffled/random and target-native retrieval; transferred queries have zero target
query forwards. Native controls are separately charged. Persistent concept/event
alignment requires separate exact labels/contracts; no map is silently reused.
Common full-width orthogonal rotation must preserve native within-space cosine.

Pre-final expansion amendment: the measured distinct populations admit more than
the initial two sizes in both directions. Use family **240**, replacing 48, for
all reported transfer intervals: five possible sizes × two directions × two
spaces × six maps × two comparisons. This is conservative for blocked cells.
The secondary comparator is the development-best identity/Procrustes/ridge method
per direction and space (largest admitted matched size for selection); compare
that fixed method at the same size in final cells. Spectral conditioning is the
conditioned treatment; shuffled/random remain controls. This amendment is committed
before any final-label access and does not change the absolute resource deadlines.

The committed resource plan locks absolute 4h primary/8h numerical windows,
16 GiB registered RSS, 6 GiB new root artifacts, >=20 GiB free disk, <=5s monitor
gap and 600s inference verification reserve. No deadline reset. Preserve failed
jobs and immutable partial outputs. Shared-host timings are not isolated CPU
benchmarks. Metadata/hash publication audits are outside the child supervisor.

Run the full suite in a fresh detached checkout, selected cached refits, fresh
cache-disabled inference, corpus reconstruction, actual main and native recovery.
Publish all gate outcomes, metrics, native receipts, failure/resource registries
and artifact hashes. Keep licensed raw data/weights outside Git. Push without
force only to the verified fork and verify local/Git/GitHub SHA agreement and a
clean tree after publication.
