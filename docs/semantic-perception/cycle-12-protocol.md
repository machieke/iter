# Cycle 12 preregistration

Baseline `bdf450bccc3195ab92f897ba63ddc821fe6a6927`; branch
`research/semantic-perception`; publication only to verified `fork` on machieke/iter.
Previous reports remain unchanged. Experimental defaults, permanent ontology
promotion and irreversible identity union remain disabled. No hosted/paid calls,
private-data transmission, deployment or master merge. Read the Cycle 11 report,
native contract, package matrix, selection and reproduction alongside source.

## Population and sealing

Use the existing pinned, licensed Re-DocRED and UP English EWT archives without
redownload. Re-DocRED targets 256 training, 24 calibration, 32 development and 48
final documents. UP targets 256/24/48/96 sentences, at most two per document and
at least 48 final document groups where available. Hash-order namespaces are
`cycle12-component` and `cycle12-role`. Preserve original upstream partitions;
exclude all prior-cycle exposed source groups and normalized/near-duplicate text
(five-token Jaccard >=.8), and within-cycle cross-split source overlap. Deduplicate
mention annotations; quarantine sources with ambiguous exact-span identities.
Report deficits rather than replacing missing groups or relabeling duplicates.
Pretraining overlap remains unknown. Prior finals are regression only.

Build immutable corpus/manifests and hash locks with final labels sealed outside
Git. Read final labels only after committing implementation, data/encoder locks,
development selection and calibration status. Preserve failed final inputs in
denominators; no post-final semantic repairs without a new cycle. Component
annotations do not establish full contextual graph, scope or downstream QA
quality. Independently reviewed contextual gold currently remains unavailable
(0/200 messages, 0/100 sequences); those gates are BLOCKED_ANNOTATION. No generated
or authored fixture is independent gold. Probability calibration and selective
commitment reliability are unavailable absent a suitable independent population.

## Implementation and fixed comparisons

Implement `registration-v1` using the existing native occurrence/proposal/view/
hypothesis contracts. Occurrences register without referents, embeddings or world
claims. Native operation records identify occurrence, evidence version, operation
and representation contract. Native state is authoritative; durable ingress and
worker leases remain operational. Cancellation is cooperative; stale evidence
versions cannot publish. History is immutable; only active derived cache/work
markers may expire. Explicit old-contract incompatibility requires fresh ingest.

Span generators: frozen shared-64 role lattice; independent category quotas;
parser/NER/role union; high-recall bounded lattice. Development registration caps
64/128/256/512 and bounded-all (hard 1024 proposals, 32768 source characters).
No exhaustive quadratic spans. Exact duplicate components share an occurrence
but accumulate kinds. Preserve nested/discontinuous components; charge all atoms,
bytes, rejected offsets and overflow. Separate generator/admission/native recall
and downstream retrieval/decision misses. Choose automatic span policy/cap by
development mention macro recall subject to argument-head recall degradation
<=.02 versus frozen shared-64; ties prefer lower cap then fixed policy order.
If no eligible policy exists, retain frozen baseline and report selection failure.

Registration, encoding, entity search, event construction, document relations and
inference budgets are independent. Compare refinement checkpoints 16/32/64/128
operations, charging registration and scheduler overhead. Source-linked n-ary
event propositions and scoped assertions retain the Cycle 11 contract. Deferred
NIL, unresolved and alternative identity hypotheses are distinct; retrieval misses
do not establish novelty. No tentative chain becomes unconditional equality.

Identity controls use identical native admitted occurrence universes: no-link,
lexical, contextual, learned resolver, graph compatibility, fused, immediate,
strict and deferred policies, plus gold-mention/gold-candidate oracles. Bounds
16/32/64/128 are development diagnostics; top-K alternatives include NIL. Choose
bound/policy by end-to-end development macro pair F1 among policies improving
micro precision over frozen strict; ties prefer smaller bound. Report failures
and retain tentative alternatives. Raw scores are not probabilities. Pair and
MUC/B3/CEAF-e metrics use documented valid partitions with missing mentions.

Relations compare ranked pairs, local frames, cross-sentence lexical/referent
links, semantic neighbors and a deduplicated quota union. Total cap 256 ordered
pairs; union quotas initially 96 ranked/64 local/64 cross-sentence/32 semantic,
unused capacity deterministically redistributed. Select channel policy by
development candidate macro recall at equal cap; ties prefer fewer candidates.
Report direction, endpoint misses and provenance. Same-positive predicate
supervision, gold endpoint/candidate/predicate oracles remain separate. Missing
annotations are not certified negatives; do not calibrate existence probabilities.
Scoped predicate discovery stays at existing mechanics.

Reuse pinned BGE-M3 layer 24, 1024D FP32 CPU, tokenizer-specific 512/64 windows,
FP64 prefix pooling/L2 and frozen 398D relation features. Reuse token states within
each source/contract for lazy pools, never per-span contextual transformer calls.
Record forwards/sequences/tokens/pooling/storage and index cost. Pinned FastCoref
is tentative source-correlated evidence with exact span mapping and unmatched
spans counted. No new alignment grid; any retained map is a compatible frozen
diagnostic only. Neural admission starts with two development documents, then
forecasts complete train/development/final/control cells with verification reserve.
First 24 final Re-DocRED documents form matched contextual/isolated/batch-8 cost
cohort. Explicitly label the fixed contextual-trained scorer comparison; no claim
of separately trained isolated quality without that experiment.

Native storage cells: 64/256/1024/4096/16384 occurrences, subject to complete-cell
resource forecasts. Separate registration/vector/refinement costs, overlap and
multiple discourses; record atom/journal/vector size, RSS, insertion/readback
percentiles, scans, restart/rebuild and correction. Derived caches and pending
work are bounded; evidence/history are never silently evicted. No total-memory
bound is inferred from per-message caps. Block unsafe sizes explicitly.

Schedules: eager frozen/eager high-recall/lazy FIFO, random, local, frozen event,
task-directed and supplied oracle. Identical admitted spans/evidence isolate
scheduling. FIFO aging every fourth dispatch, bounded fanout/hops and cancellation
prevent starvation. Quality versus actual elapsed cost with 5% parity tolerance,
operations, queries, vector reads/forwards, first-useful answer and utility-area
are separate. Independent utility gate stays blocked if only authored workload
exists. Existing attention is inspected before extension.

Actual PeTTa/PLN uses identical observation/rule stamps across lookup/rules/PLN/
no-feedback and empty/relevant/irrelevant/misleading contexts. Inference and
attention never add independent support to their premises. Authored scenarios
cover all required Cycle 12 families, including pending-work restart, stale-job
rejection, long Unicode windows, misleading context, correction and fairness.

## Statistics, selection and gates

Paired source-cluster bootstrap: 10000 replicates, seed 12, minimum 20 independent
source groups. Primary component family eight: native mention recall, argument
recall, identity macro pair F1, identity precision, relation candidate recall,
relation F1, Late Chunking quality and lazy utility. Full semantic family six.
Exploratory sweeps and post-final diagnostics do not become confirmatory wins.
Report source means/adjusted bounds, absolute micro/macro quality, all failures,
denominators, and annotation-relative precision. No thresholds selected on final.

Locked gates: mention recall +.15 with adjusted lower bound >0 and argument-head
recall noninferiority .02; identity macro pair F1 +.05 with lower bound >0 and
improved micro precision; selective precision >=.80 at >=.20 eligible coverage
with conservative bounds only if adequate calibration labels exist; relation
candidate recall +.15 and relation macro F1 +.05, each lower bound >0; full graph
and downstream QA each +.05 with lower bound >0; lazy cost saving >=25% with
quality lower bound >=-.01 or +.05 quality at 5%-matched measured cost; Late
Chunking fewer forwards and quality lower bound >=-.01. Blocked/unavailable
gates cannot pass by abstaining or lowering denominators.

Mandatory native fixture gates: insertion/readback, main loop, correction,
cancellation/stale rejection, restart/replay with no duplicates, no unintended
unconditional facts or unrelated loss, exact retained/rebuilt graphs and numeric
drift <=1e-10 where applicable. These are fixture guarantees, not population risk.

## Resources and verification

The immutable resource plan sets absolute 4h neural/8h numerical deadlines,
16 GiB aggregate registered RSS, 6 GiB new artifacts, >=20 GiB free disk, <=5s
monitor gap and 600s neural verification reserve. Never reset deadlines. Every
substantive job uses the existing resource supervisor, unique names/directories
and preserved logs. Reused environment/assets and metadata/edit/hash/publication
work are disclosed outside registered scope; CPU/electricity is unpriced and
timings are shared-host observations. Prioritize native WP02–09 before sweeps.

Reproduce baseline 304 tests; final full suite and actual main/restart from a
fresh detached frozen checkout, with corpus reconstruction, cached refits and
cache-disabled inference distinguished. Reused environment is not independent
reinstallation. Publish all requested reports, locks, cell/gate registry, native
receipts, metrics, failures/resources and artifact hashes. Keep raw licensed data,
weights, private journals and large caches outside Git. Commit results and push
only verified fork without force; local HEAD, remote Git and GitHub API must agree
and the tree must be clean. Preserve failures and state the next evidence-driven
decision.
