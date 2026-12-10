# Cycle 10 preregistration

Frozen baseline: `81598b89d975c64c38388329be2b1b2b94855dbf`. Publication is
`fork/research/semantic-perception`, verified to target `machieke/iter`. All prior
results remain intact. This protocol precedes new final evaluation. Experimental
defaults and permanent ontology promotion remain off.

## Architecture and implementation priorities

One pinned native PeTTa process owns contextual semantic state. Retain the typed
local bridge, transaction, immutable identities and durable journal. Main-loop
`&self` contains executable agent machinery, not copies of unconditional perceived
facts. Add bounded native contextual readback to ordinary model requests and an
explicit refinement interface to existing tools/worker. Execute the actual
unmodified entrypoint with a loopback mock model transport and local channels;
record the distinction between real control flow and scripted generative output.

Use separate occurrence, referent, concept, predicate, assertion and event IDs.
Candidate scores and attention are not confidence, posterior or new evidence.
Provisional discovery has scoped identities and append-only lifecycle records;
no synonym or entity merge is authorized by cosine or spelling alone. Unknowns,
competing interpretations, source identity and history survive refinement.

Compare syntactic, hierarchical, deterministic ranking and redundancy-aware span
selection at budgets 32/64/96, plus fixed windows. Preserve nesting and exact
Unicode/component offsets. Relation features concatenate ordered contextual
endpoint pools, signed difference, product, intervening and predicate/head pools
and role/type features from the same forward. Bound pair generation to 256 ordered
pairs/document, nearest first, with omitted positive relations in recall.
Evaluate gold endpoints before automatic endpoints. Unknown/unannotated pairs
are not negative training labels. Prototype and linear classifiers use identical
positive supervision; lexical/dependency is the unsupervised control. Any learned
resolver is a component diagnostic, not independently validated cross-turn gold.

Audit existing attention: the main loop has fast/slow pacing, not a semantic
attention store. Add the smallest opt-in adapter: native activation records,
typed edges, maximum 2 hops, fanout 8, 64 active nodes, max-path aggregation,
decay .5/hop and .8/message. Use existing worker budget and FIFO every fourth
dispatch. Compare FIFO, local salience, graph spreading and authored oracle
priority on a finite task fixture; report operation and wall costs separately.
Actual PLN retains scoped diagnostic truth constants. Compare direct lookup,
deterministic rules and PLN using identical observations and query cohorts.

## Populations, selection and metrics

Build a new Re-DocRED component cohort excluding all Cycle 8 and 9 sources and
earlier normalized/near-duplicate contexts (five-token Jaccard >= .8). Select by
SHA-256 order with namespace `cycle10-component`: 128 training, 16 calibration,
24 development and 48 final documents, disjoint by source. Reuse pinned lawful
local archives. Seal final labels until committed implementation, data, encoder,
selection and calibration locks. Prior examples are regression fixtures only.
Full independently reviewed contextual messages/sequences remain unavailable
(targets 200/100); report `BLOCKED_ANNOTATION` rather than manufacture human gold.

The primary component comparison freezes Cycle 9 hierarchical mode with feedback
off. Add chunk selection, recognition/reuse, relation proposals, coreference,
graph feedback, attention and PLN one at a time; separate graph hypotheses from
asserted observations. Use gold span/referent/relation/full atom substitutions.
Gold annotations supply narrow entity clusters and Wikidata relations, not scope,
correction, lexical-sense reliability or independent downstream QA. Publish an
explicit versioned direction/role mapping; unmapped predicates remain unsupported.

Report micro and macro exact spans, coreference pairs, supported cluster metrics,
directed relation recall, annotated-positive relation classification and candidate
coverage, graph query results, unknowns, missed endpoints and failed inputs.
Unannotated extracted relations are unverified, not automatically false. Raw
closed-world benchmark precision is labelled an annotation-relative diagnostic.
Use 2,000 paired source bootstrap replicates, seed 10, Bonferroni family 8 for
component contrasts and family 6 for full semantic gates, at least 20 documents
and 5 groups. Use conservative Wilson bounds for rare fixture errors; no population
guarantees. Dev selection maximizes macro entity-span F1 at budget 64, then fewer
proposals, then fixed order syntactic/hierarchical/ranked/redundancy. Relation
model selection uses annotated-positive macro F1; ties favor prototypes over
linear. No final threshold tuning or calibration from absent labels.

Acceptance is locked to the user specification: graph/query/coreference/relation
gain >= .05 with positive adjusted lower bound; provisional false splits improve
without increased false merges on independent gold; attention >=25% cost saving
at quality margin .01 or >=.05 quality gain at matched cost; transfer target-native
MRR noninferiority margin .05 plus candidate recall. Fewer contextual forwards
must be accompanied by task/representation-quality measurement. Engineering
requires actual main-loop queries, correction/restart, exact retained/rebuilt
state, zero unintended unconditional facts/unrelated loss/replay duplicates.
Posterior drift <=1e-10 only where posteriors exist; otherwise score/state drift
and calibration unavailable. Missing independent scope labels block full gates.

## Encoders, transfer and resources

Reuse pinned BGE-M3 layer 24 FP32 CPU, 512/64 context windows and normalized mean
pooling. Admit independent local mxbai-embed-large-v1 layer 24 under its own exact
tokenizer/preprocessing contract. No Cycle 8 layer-12 map is compatible. Freeze
asset hashes before forwards. Fit entity/concept/relation spaces separately.
Start a 1,000-span paired pilot; admit a 5,000-span cell only after actual measured
time/memory/available-pair forecasts. Smaller available cohorts are labelled
insufficient, not silently substituted for 1k/5k. Compare native, identity where
dimensions match, orthogonal Procrustes, ridge, spectral conditioning and seeded
shuffled/random controls. Query source encoder only against fixed target indexes;
target-native comparison forwards are separately counted. No larger grid required.

The committed resource plan locks absolute 4-hour neural and 8-hour numerical
windows, 16 GiB registered RSS, 6 GiB new artifacts, >=20 GiB free disk, 5-second
monitor gap and 10-minute neural verification reserve. Reuse the unchanged
supervisor with `.semantic/cycle-10`; expired Cycle 9 admission is never extended.
No paid calls/GPU, deployment or private-data transmission. Preserve all failed
jobs and blocked cells, source/model assets outside Git, and measured forecasts.

## Publication

Commit implementation milestones and selection/calibration before final labels.
Publish all gate outcomes, package matrix, reproduction, cell/failure/resource
registries, actual native deltas/queries, main-loop receipts and artifact hashes.
Verify a fresh checkout full suite, cache-disabled inference, selected refits,
native replay/rebuild and corpus hashes. Disclose reused dependencies. Push without
force to verified fork, check local/Git/GitHub full SHA equality and clean tree.
