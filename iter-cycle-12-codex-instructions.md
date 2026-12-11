# Cycle 12 — High-Recall Contextual Atomization and Lazy Semantic Grounding

## 1. Mission and execution contract

Repository: `machieke/iter`. Branch: `research/semantic-perception`. Publication remote: `fork` (verify URL before pushing). Frozen baseline: `bdf450bccc3195ab92f897ba63ddc821fe6a6927`.

Implement and evaluate an opt-in natural-language-to-native-PeTTa-AtomSpace perception loop that registers high-recall contextual occurrences cheaply and progressively interprets them under the Iter Anytime Agent's computational budget. The primary output is actual queryable contextual atoms and expressions, not a detached graph, dictionary ranking, or embedding benchmark. Preserve the existing channel response and executable `&self` isolation. Do not enable experimental defaults, permanent ontology promotion, or irreversible identity merging. Do not modify previous cycle reports. No paid API/GPU, external data transmission, deployment or master merge is authorized.

Execute the work, not merely write a plan. Record unavailable and blocked work honestly. Do not substitute authored or generated gold for independent human annotations. If quality gates fail, publish the failures and retain the baseline behavior.

## 2. Baseline evidence and hypotheses

Read `docs/semantic-perception/cycle-11-results.md`, its protocol, atom contract, package matrix, selection and reproduction guide, plus actual implementation. Reproduce the 304-test baseline. Cycle 11 reports 458/1294 unique gold mentions present in the selected native mention set; 206/313 antecedent queries miss an eligible bounded candidate. Coreference strict macro F1 .05188, precision .05199, recall .05291; frozen Cycle 10 .08674/.07209/.31570; FastCoref .13311/.10727/.32275. Role-aware composition improves argument-head and event-grouping F1 but sacrifices mentions. Local event candidates cover only 7/1829 document relations versus 325/1829 for frozen ranked pairs. These are diagnostics on that population, not thresholds to compare unpaired against new data.

Late Chunking: 24 contextual forwards versus 3247 isolated and 416 batched; 26.47 versus 1072.06 and 480.29 seconds; fixed contextual-trained positive predicate scorer 239/462 versus 130/462. Preserve the exact qualified scope of that quality result. All four selected transfer maps fail; event scheduling needs 53 operations like FIFO and more native queries. Full contextual gold remains 0/200 messages and 0/100 sequences.

H1: high-recall registration increases native mention coverage without sacrificing argument coverage or causing unbounded growth.
H2: deferred, reversible identity hypotheses improve selective identity precision and coverage versus immediate decisions.
H3: complementary local and document-level relation proposals improve candidate coverage and useful contextual expressions.
H4: lazy, task-directed refinement improves quality at matched cost or reduces cost at matched quality.
H5: actual AtomSpace context improves subsequent interpretation without manufacturing independent evidence. All hypotheses may fail independently.

## 3. WP01 — Audit, reproduce and preregister

Inspect actual native atom schemas, socket bridge, worker stage leases, attention accumulator, main loop, journal, vector contracts, FastCoref adapter, role extraction and evaluation code. Record paths and entry points. Reproduce baseline tests and selected fixtures; distinguish fresh inference from cache replay. Create protocol, exact planned-cell registry, data and encoder locks, resource ledger and explicit primary contrasts before final access. Freeze implementation and development selection before releasing final labels. Use source-disjoint new train/calibration/dev/final splits, exclude all previously exposed sources and near duplicates, deduplicate mention identities before lock and quarantine ambiguous exact-span labels. Prior final data are regression only. Report pretraining overlap unknown.

## 4. WP02 — Separate registration from refinement

Design a versioned state machine: REGISTERED -> REPRESENTED -> CANDIDATES -> REFINED; allow partial progress, abstention, invalidation and re-entry. State is per occurrence and per refinement operation, not a single document flag. A registered occurrence need not have an embedding, referent or concept. An unresolved occurrence is valid data, not an asserted world fact. Keep durable ingress, completed stages and pending work distinct. Idempotent operation keys include occurrence, input/evidence version, operation and model/contract version. Cancel cooperatively; stale jobs cannot publish after evidence changes. Preserve native transaction and journal recovery semantics. Do not duplicate semantic authority in SQLite.

## 5. WP03 — High-recall contextual span lattice

Generate source-aligned candidates from token/phrase heads, noun phrases, named entities, pronouns, multiword expressions, predicates, argument spans, clauses and nested propositions. Preserve overlapping and discontinuous spans where supported; exact duplicate offsets share occurrence identity while retaining multiple proposal types. Distinguish entity mention from argument head and proposition. Never enumerate all O(n^2) spans without a bounded admission policy. Use deterministic offset and Unicode validation, document/window identity, cross-window deduplication and explicit truncation/coverage accounting. Compare frozen shared-64, independent category quotas, union of parser/NER/role proposals, and high-recall lattice. Report proposal recall before registration and native recall after registration separately. Audit where each gold mention is lost: generator, admission, offset, registration, candidate retrieval, or decision. Do not use gold to generate automatic candidates.

## 6. WP04 — Independent budgets and encoding

Separate budgets for registration (atom count, bytes, source length), contextual encoding (tokens/windows), entity candidate search, predicate/argument composition, document relations, and inference. Sweep registered caps 64/128/256/512 and a bounded all-proposals arm; refinement budgets 16/32/64/128 operations as development diagnostics. Report overflow and deferred candidates; no silent drops. Preserve BGE-M3 pinned layer-24 1024D FP32 CPU contextual window 512/64 and FP64 pooling/scoring contract from Cycle 11. Reuse immutable token states for multiple spans, lazy pooling, and cached prefix sums; no per-span transformer calls in the contextual arm. Count encoder calls, sequences, tokens, pooling work, storage, and index construction. Handle long windows, padding, discontinuity, and suffix/prefix influence. Retain isolated/batched controls on matched spans; if comparing semantic quality, train matched scorers separately or label fixed-scorer comparison. No new broad rotation grid; retain native views and frozen compatible maps only as diagnostic controls. Never silently substitute incompatible representations.

## 7. WP05 — Native occurrence atoms

Reconcile illustrative schema with existing contracts, do not introduce a parallel incompatible ontology. Required semantics: stable occurrence ID derived from discourse/source/message revision and exact spans; source evidence; candidate semantic kinds; representation references; pending/refinement state; competing referent/type hypotheses; contextual expressions with scope. Example (illustrative, not executable contract):

```metta
(Occurrence occ-42 context-9 span-42)
(ProposalKind occ-42 EntityMention)
(ProposalKind occ-42 Argument)
(RefinementState occ-42 Registered)
(IdentityHypothesis occ-42 entity-7)
(IdentityHypothesis occ-42 NIL)
```

Keep occurrence, referent instance, persistent concept and predicate identity distinct. Native query must retrieve registered unresolved occurrences, candidates and provenance without triggering inference. Source text stays data. Registration must not assert ownership, type, or other facts. Verify exact replay, atomic insertion, source isolation, native restart and ordinary main-loop access. Preserve history and dependency invalidation.

## 8. WP06 — Storage and growth

Measure native atom counts, journal bytes, vector bytes, RSS, insertion/readback p50/p95/p99, query scans, restart/rebuild and correction costs at 64/256/1024/4096/16384 occurrences where admitted. Include realistic overlap, repeated mentions, long contexts and multiple discourses. Separate native registration from vector materialization and refinement. Compare eager versus lazy vector allocation. Implement bounded retention/eviction of derived caches and pending work; do not silently delete evidence or historical identities. Any archival design must preserve retrieval and replay semantics; if unavailable, report growth and leave policy off. Test concurrent reads/writes and cancellation. Do not claim constant-time or bounded total memory merely from a per-message cap.

## 9. WP07 — Learned coreference as evidence

Reuse pinned FastCoref assets and contract from Cycle 11 if available; otherwise report unavailable. Compare no-link, lexical, contextual, learned resolver, graph compatibility, fused and oracle candidates on identical native occurrence universes. Keep learned predictions as tentative evidence with provenance, not irreversible union. Map resolver spans exactly; unmatched spans and missing antecedents count as misses. Compare antecedent bounds 16/32/64/128 and retrieval-assisted long-distance candidates; charge all work. Include pronouns, nominal references, same-name different entities, cross-sentence and cross-turn cases. Separate mention detection, candidate recall, ranking and commitment. Evaluate gold mentions and gold candidate oracle independently. Report pair precision/recall/F1 and MUC/B3/CEAF-e on valid partitions, with missing mentions accounted for; no gold-only metric as primary end-to-end result.

## 10. WP08 — Competing identities and selective commitment

Maintain top-K alternatives, NIL/new referent and unresolved/abstain as distinct states. A retrieval miss is not proof of novelty. Keep stable occurrence-local identities until evidence supports a reversible binding. Test lexical, contextual, resolver and graph scores, margin and conflict controls; do not interpret scores as probabilities without held-out calibration. Use candidate and commitment metrics separately, including false merge, false split, NIL precision/recall, selective risk/coverage, cluster consistency and revision after later evidence. Prevent transitive propagation of uncertain links into unconditional identity. Evidence derived from same source is not independent. If calibration labels are inadequate, report unavailable and retain tentative alternatives. Compare immediate commitment, strict fallback, deferred and oracle policies at matched evidence and cost.

## 11. WP09 — Complementary contextual relationships

Retain event-centered n-ary expressions for local predicates and arguments, but restore document-level candidate discovery as a separate complementary channel. Compare frozen ranked pairs, local event frames, cross-sentence referent-linked pairs, bounded semantic-neighbor pairs and union with per-channel quotas. Deduplicate ordered candidates while preserving provenance; distinguish direction, scope, event instance and relation type. Use actual native expressions for local events, attributes, discourse links and hypotheses. Separate candidate existence, predicate interpretation and factual support. Unannotated Re-DocRED pairs are not certified negatives; use positive-only diagnostics and independently labeled negatives where available. Do not force a predicate for every pair. Measure endpoint coverage, candidate recall, conditional classification, end-to-end relation F1, precision and candidate cost; gold endpoints/candidates/predicates are separate oracle substitutions. Keep provisional predicate discovery limited to existing scoped mechanics; no new ontology promotion.

## 12. WP10 — Lazy grounding and compositional refinement

Implement resumable operations for pooling, candidate retrieval, identity hypotheses, event role construction, relation proposals, scope refinement and inference. Use native queryable state and versioned dependencies. Allow cheap registration of all admitted spans before expensive refinement; an explicit pending state is preferable to a false commitment. Compare eager frozen pipeline, eager high-recall, lazy FIFO, lazy priority and oracle schedules. Match registered candidates and evidence when isolating scheduling. Measure end-to-end graph and query utility at budget checkpoints, not only completed operations. Include active/passive paraphrases, role reversal, negation, modality, time and attribution; preserve source provenance and do not collapse genuinely different events. Use actual agent tools to request refinement of unresolved occurrences. No live hosted model required; deterministic loopback proves control flow only.

## 13. WP11 — Task-directed attention

Audit existing attention accumulator before adding mechanisms. Prioritize query-relevant unresolved occurrences, missing argument slots, competing identities, contradictions and dependent claims; estimate marginal utility per measured cost. Use only information available at dispatch, never final labels. Compare FIFO, random, local salience, frozen graph/event scheduler, task-directed policy and supplied oracle separately. Include scheduler overhead, native queries, vector reads, encoder and inference time, persistence and cancellation. Use fairness/aging and bounded fanout; prevent starvation and duplicate support. Compare at matched measured cost (proposed 5% parity tolerance, preregister) and report quality-cost curves, time to first useful answer, area under utility curve and total completion. Oracle priorities are not a deployable policy. If no independent utility gold, report authored mechanics only.

## 14. WP12 — Evidence accumulation and actual PLN

Use actual pinned PeTTa/PLN over contextual expressions, not a Python substitute. Keep observations, hypotheses, derived suggestions, attention and truth values distinct. Test direct lookup, deterministic rules, PLN and no-feedback controls on identical evidence. Include informative nonneutral rules, competing interpretations, duplicate and correlated evidence, contradictions, source-scoped correction and withdrawal. Rule/observation stamps must be retained. Do not equate PLN strength/confidence with normalized candidate posteriors. Inferred relations cannot become independent evidence for their own premises. Compare empty, relevant, irrelevant and misleading AtomSpace context; require measurable improvement on independent gold for quality claims. Exact retained/rebuilt state and dependent invalidation mandatory in fixtures.

## 15. WP13 — Evaluation design and acceptance

Acquire fresh human-annotated component cohorts (Re-DocRED, UP English EWT or equivalent pinned licensed data) with target >=48 final documents for each applicable document-level comparison and sufficient dev/calibration support; do not reuse exposed finals. Aim for 200 independently reviewed contextual messages and 100 sequences with mention/referent, scope, relation, correction and downstream QA labels; no commissioning or paid service authorized. If unavailable, explicitly block full semantic and calibration gates. Authored fixtures are mechanics, public component labels are narrow quality evidence. Audit annotation duplicates, ambiguous spans, licensing, exclusions and group identities before final release. Preserve missing/failed inputs in denominators. Use paired source-cluster bootstrap, >=10000 replicates or justified adequate tail resolution, fixed seed and preregistered multiplicity families. Report point estimates and adjusted intervals; no post-final threshold tuning.

Proposed primary gates (lock before final):
- Native mention recall: >=15 percentage-point gain versus frozen matched baseline with positive adjusted lower bound; argument-head recall noninferiority margin .02; report precision and F1 to expose overgeneration.
- Identity: >=5-point macro pair F1 gain with positive lower bound and improved micro precision; selective commitment target precision >=.80 at >=.20 eligible coverage with conservative confidence bounds only if adequate independent labels. Otherwise unavailable, not passed by zero commitments.
- Relation candidate recall: >=15-point gain versus frozen ranked-pair baseline, positive adjusted lower bound; report candidate counts and cost. End-to-end relation macro F1 >=.05 gain, positive lower bound.
- Full contextual graph F1 and independent downstream query accuracy: >=.05 gain each, positive lower bounds; blocked without independent contextual gold.
- Lazy anytime: >=25% measured end-to-end cost reduction with quality lower bound >=-.01, or >=.05 quality gain at matched measured cost; require actual task quality and charge registration/scheduler overhead. Report separate latency and memory results.
- Late Chunking regression: fewer forwards on matched pools, component quality lower bound >=-.01 on adequate independent cohort. Keep fixed-scorer versus retrained comparison distinct.
- Mechanics: actual native insertion/query, main loop and restart, exact replay no duplicates, zero unintended unconditional facts in fixtures, no unrelated atom loss, exact retained/rebuilt graph, score drift <=1e-10 where applicable. These are fixture guarantees, not population risk estimates.

Required authored scenarios: Jaguar vehicle/animal delayed context; same-name separate discourse; repeated unfamiliar concept; pronoun and nominal coreference; cross-sentence relation without shared local event; active/passive and role reversal; negation/modality/reported speech; ownership correction with sender isolation; long overlapping windows and Unicode; cancellation between registration and refinement; restart with pending work; misleading prior; bounded workload with high-priority query and starvation check. Publish actual native before/after queries, atoms, provenance and costs.

## 16. Resource and execution plan

Proposed local limits: 16 GiB aggregate registered RSS, 6 GiB new artifacts, >=20 GiB free disk, <=5 s monitor gap, 4-hour primary and 8-hour numerical windows. Lock absolute deadlines before work; do not reset. Cache-first reuse pinned assets; no paid compute. Reserve verification time; forecast complete cells before admission, checkpoint safely, report resource-blocked cells rather than partial substitutes. Record every command, exit, retry, resource scope and forward count; distinguish failed research gates from failed process attempts. Prioritize WP02–09 and native integration before attention sweeps. No broad alignment, high-width or ontology expansion. Record unmetered local costs and shared-host timing caveats.

## 17. WP14 — Verification and publication

Run baseline and fresh detached-checkout final tests, actual native and main-loop fixtures (mock transport explicitly labeled), restart, concurrent replay, correction, cancellation, stale-job rejection and exact rebuild. Reconstruct locked corpora and verify hashes; reproduce selected cached fits and fresh cache-disabled inference separately. Preserve all failed attempts and post-final diagnostic amendments; no semantic changes after final release without new cycle. Produce `docs/semantic-perception/cycle-12-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md`, machine-readable data/encoder/selection/calibration locks, cell registry, native receipts, quality/cost metrics, failure census, resource ledger, validation and artifact manifest. Keep raw licensed text, weights, credentials, private journals and large caches outside Git. Document exact reproduction commands and dependencies. Commit and push without force to verified fork branch; verify local HEAD, remote Git ref and GitHub API SHA agree, clean working tree. Report exact SHA, tests, passed/failed/blocked gates, resources and next decision. Do not claim completion of unavailable work.

## 18. Definition of done

The actual Iter agent can register a bounded high-recall lattice of contextual occurrence atoms, query unresolved occurrences, progressively refine them into concept/referent/event/relation expressions, and revise them safely as new evidence arrives. Demonstrate this in the native store and ordinary agent loop. Quantify whether coverage, identity, relation discovery and anytime utility improve on fresh data; publish negative results. Keep experimental defaults off. The research question is whether more meaningful contextual atoms become available to cognition under a finite budget, not whether another embedding leaderboard improves.
