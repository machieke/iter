# Cycle 13 preregistration

Baseline `3ee271c6a039135efe1b0823cb8f6a454cf3b97a`; branch
`research/semantic-perception`; publish only to verified `fork` (machieke/iter).
Reproduce the 330-test baseline and selected cached diagnostics in a clean detached
checkout. Preserve earlier reports. Defaults, permanent ontology promotion and
irreversible identity unions remain off. No broad alignment grid, paid API/GPU,
private-data transmission, deployment, external annotation purchase or master merge.

## Data, sealing and independent evidence

Reuse pinned Re-DocRED and UP English EWT archives, with fresh hash namespaces
`cycle13-component` and `cycle13-role`. Target 256/48/48/96 train/calibration/dev/final
source groups for each dataset. UP uses at most one sentence per source group to
make the independent group target explicit. Exclude all earlier exposed source
groups, normalized duplicates and five-token Jaccard >=.8 matches, including Cycle
12 train/calibration/dev/final sources. Deduplicate mention identities, quarantine
ambiguous exact-span labels before lock, preserve upstream train/dev/test partitions.
Do not relax exclusions to fill quotas; publish any shortfall. Prior finals are
regression only. Pretraining overlap is unknown. Raw licensed text/labels remain
outside Git; publish hashes, source-group counts and attribution.

Final labels remain sealed until implementation, selection, calibration status,
data/encoder locks and measurement source hashes are committed. No post-final
semantic retuning. Reporting/compatibility repairs require explicit amendments.
Record all failed inputs in denominators. Component labels do not establish full
contextual semantics. Independently reviewed contextual gold currently remains
0/200 messages and 0/100 sequences; search available local artifacts for suitable
independent labels, never fabricate or self-certify gold. Full graph, independent
QA, calibrated selective identity and independent scheduling utility stay blocked
unless suitable labels exist. Re-DocRED unannotated pairs are not certified negatives.

## Architecture and fixed comparisons

Keep Cycle12 high-recall registration and occurrence identity unchanged. Compare
caps 128/256/512; frozen512 is primary. Registration and typed selection are separate
native states. Preserve offsets, nested/discontinuous spans, independent structural
bounds, cancellation, version guards and history. Selection/reasoning scores are
not observations or probabilities. Native Proposal/Active/Work/Refinement contracts
carry selected/unselected hypotheses, versioned scorer identity, compatibility,
frontiers and reasons. Source text stays isolated data, never executable &self.

Selection candidates: syntax-only unary, independent learned ranker, greedy typed
selection, bounded beam, coordinate/joint optimization, and no-selection control.
Selected budgets 32/64/128 on the same registered universe. A typed graph distinguishes
exact duplicate, incompatible same-role overlap, containment, compositional parent/
child, compatible shared argument and unrelated pairs. Nested event/argument spans
are not globally suppressed. Cap graph degree/edges and search width/iterations;
report objective, expansions, convergence, time and small exact-search gap. Fixed
structural factors are declared heuristics; learned unary weights use training only.
Fit seeds 0/1/2 with source-level resampling, same supervision across solvers. Compare
syntax features and syntax plus frozen contextual projections; no-graph uses identical
unaries. Unlabeled mention spans are annotation-relative training nonmatches, not
independently verified semantic negatives. Native priors remain defeasible and
source-correlated; no new Support from scores or inferred relations.

Choose selection model/method/budget by maximum development selected mention precision
subject to recall >= registration recall minus .05 and argument-head registration
NI .02. Ties: higher mention F1, smaller selected budget, fixed method order
syntax/independent/greedy/beam/joint/none, syntax before contextual, seed 0/1/2.
If no selecting arm meets recall, retain no-selection and publish the failed Pareto
tradeoff. Pair factor multipliers are fixed development choices 0/.25/1; training
weights and thresholds never use final labels. No-selection remains a control even
when another arm is chosen. Exact and relaxed boundary results, per-kind recall,
false suppression and oracle attainable recall are reported separately.

Composition compares frozen C11, frozen C12, selected independent and joint native
composition. Joint composition considers typed compatible registered head/span
alternatives per observed role, retains missing arguments, occurrence-local referents
and source scope; it must not replace uncertain identity with equality. Budgeted
frame search uses exact enumeration on small factors and bounded beam/coordinate
choices on larger ones. Gold trigger, mention/argument, role and complete component
graph interventions are explicit oracles; full contextual graph gold is unavailable.
Choose composition by development role/grouping improvement over the stronger locked
C11/C12 baseline, with other measured endpoints NI .02; otherwise report failure and
use maximum role F1 diagnostically. UP roles remain sense-dependent head projections,
not universal Agent/Patient equivalence.

Identity compares C12 lexical16, no-link, contextual, learned FastCoref, fused,
selected-mention lexical and joint compatibility, bounds 8/16/32. Exact resolver spans
map to registered occurrences; misses remain misses. Primary pair scores count all
predictions; conventional cluster scores are secondary with an explicit universe.
Candidate recall/MRR includes missing endpoints; NIL, UNKNOWN and abstention remain
distinct. Choose development macro F1 among arms with improved micro precision over
C12, ties smaller bound then fixed policy order. No permanent unions. Risk/coverage
is descriptive without independent reliability/nonlink labels; zero commitment is
not a pass. Gold mentions and bounded gold candidates are separate substitutions.

Relations compare frozen ranked, local, lexical/discourse, semantic neighbors,
hybrid quotas, global ranking, random and lazy neighborhoods at total caps
64/128/256/512. Per-activated-atom frontiers/cursors and visited ordered pairs are
native and resumable; bound neighbor scans/fanout and keep FIFO aging. Preserve
direction, duplicate accounting, source provenance and saturation curves. Main
selection is development candidate macro recall at cap256, ties fewer candidates
then fixed policy order. All budgets remain reported; measured cost, not nominal
cap alone, defines cost claims. Gold endpoints and gold candidate oracle isolate
mention and admission loss. Unknown candidates are not assertions. Classifiers:
frozen398 linear/prototype and declared event/context or evidence-reranking controls
with identical annotated positive training pairs; three fit seeds. Choose on dev
positive accuracy, with end-to-end annotation-relative F1 also reported. Contextual
states are shared; no hidden per-pair forwards. Source spans are required for an
assertion; NONE requires suitable supported-absence labels, otherwise UNKNOWN/ABSTAIN.

Native operations include selection, identity, composition, neighborhood expansion
and actual PeTTa PLN. Compare unaries, typed pair factors, joint search and native
reasoning on authored nonneutral factors. Prior conditions share schema and source
evidence; record empty/relevant/irrelevant/misleading effects, conflicts, stamps,
withdrawal and exact rebuild. No calibrated-inference claim without independent gold.

Scheduling compares FIFO/random/local/graph/task/oracle on identical native registered
universes and tasks, randomized arm order with three warm/cold repetitions, seeds
0/1/2. Record first useful supported query, quality-time area, native queries,
encoder calls, total time, failed/stale operations, deadline checkpoints and starvation.
Compare observed times within 5%; all overhead is charged within each explicitly
stated timing boundary. Authored tasks prove mechanics only; oracle is supplied
priority, not deployable. Actual Iter main/restart use scripted loopback transport,
not live generative quality. Do not mask the existing five-second tool deadline.

Logical active/registered/episodic/semantic tiers retain one native authority.
Bound active selection and derived vector caches; retain all evidence/history.
Optional reversible archive is lower priority: defer explicitly if dependency-safe
correction/reactivation cannot be verified. No destructive deletion, no total-memory
or constant-time claim. Benchmark 64/1024/4096/16384 occurrences with insertion,
queries, invalidation/reactivation, restart/rebuild, journal/archive bytes and RSS.

## Statistics and gates

Paired source-group bootstrap, 10000 replicates, seed13, minimum20 independent
groups. Primary component family12: registration recall, selected precision,
selected recall, argument registration, composition role, composition grouping,
composition argument, identity F1, identity precision, relation candidate recall,
relation F1, Late Chunking quality. Independent semantic/utility family4, blocked
when annotations unavailable. Report micro/macro values, all eligible cases,
adjusted bounds and per-source failures. Exploratory/oracle cells cannot replace
locked primary endpoints. Rare-event/commitment claims need conservative bounds
and independently labeled reliability; otherwise unavailable.

Locked gates: registration and argument-head recall NI .02 to C12; selected precision
+.10 with recall NI .05 to matched registered recall; composition role or grouping
+.05 over stronger locked matched baseline with other endpoints NI .02; identity
macro pair F1 +.05 and positive micro precision gain; selective identity precision
>=.80 at coverage>=.20 with independent labels; relation candidate recall +.15 at
matched pair budget, relation F1 +.05; full contextual graph and independent QA each
+.05; anytime >=25% measured cost saving with quality NI .01 or +.05 quality at
5%-matched cost on independent tasks. Gain gates need positive adjusted lower bound;
NI gates need lower bound above negative margin. Late Chunking preserves the exact
contract, fewer forwards and fixed-scorer quality NI .01 on first24 final sources.
Native mechanics require zero fixture violations, exact semantic rebuild excluding
only Delta hashes and operational timing telemetry, applicable raw score drift<=1e-10.
Failures and infeasible precision/recall tradeoffs are published, not relabeled passes.

## Resources, admission and publication

Absolute 4h neural/8h numerical deadlines are in cycle-13-resource-plan.json and
private tier locks, starting before baseline jobs. Never reset after failures.
16GiB aggregate registered RSS,6GiB new-root artifacts,>=20GiB free disk,<=5s gaps,
two inference threads,$0 paid API/GPU,600s verification reserve. Every substantive
job uses cycle8_resources with a unique immutable name/output directory. Pilot two
development sources before forecasting complete neural cohorts and controls.
Cache-first reuse pinned BGE-M3 layer24 1024D FP32 CPU/512-token64-overlap/FP64 pooling
and FastCoref. Metadata, edits, hashing and publication checks are unmetered; local
CPU/electricity unpriced. Priority WP03–09 and native verification before archive.

Freeze before final, then run full suite, actual main/restart, native cancellation/
concurrency/correction/rebuild, reconstructed corpus hashes, selected cached refits
and fresh cache-disabled inference in a clean detached checkout. Reused environment
is not independent reinstallation. Publish all required reports, plots, data/model/
selection/calibration locks, cell/per-source/gate ledgers, failed attempts, resource
samples and artifact hashes. Keep raw source/weights/private journals outside Git.
Commit and push only fork without force; verify local/Git/GitHub SHA and clean tree.
