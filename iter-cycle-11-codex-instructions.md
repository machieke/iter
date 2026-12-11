# Cycle 11 — Compositional Semantic Atomization and Contextual Identity Resolution

## 1. Mission and repository

Implement and evaluate compositional natural-language perception in the actual Iter Anytime Agent. The authoritative output is native PeTTa AtomSpace atoms and expressions, not a detached graph, JSON extraction, or embedding benchmark. Contextual embeddings are a mechanism for recognizing, constructing and connecting atoms; persistent symbolic identity is independent of model coordinates.

- Repository: `machieke/iter`
- Branch: `research/semantic-perception`
- Frozen baseline: `1098b17743a4d2c43808d3e31c5ec94d5fdb3e7a`
- Publication: verified fork remote, no force push, no master merge.
- Preserve all previous reports and negative results. Keep experimental defaults and permanent ontology promotion disabled.
- No paid API/GPU use or private-data transmission without explicit authorization.

Read `docs/semantic-perception/cycle-10-results.md`, its protocol, architecture audit, selection, reproduction guide and current implementation before changing code. Resolve actual runtime names and contracts from source; examples below are semantic specifications, not assumed executable MeTTa syntax.

## 2. Baseline evidence and priorities

Cycle 10 reports 271 tests; actual main-loop control flow with a deterministic model mock; 16 contextual forwards versus 2,084 isolated and 267 batched; contextual coreference macro F1 .07137, precision .06495, recall .23762; unique-occurrence recognition fusion MRR .94972 (post-final diagnostic, 287 eligible queries); automatic relation macro F1 .01339 and candidate coverage 288/1677; gold-endpoint linear relation macro F1 .07097. Selected 5k atom Procrustes MRR .73104 versus native .90903, and spectral relation MRR .22493 versus native .30160. Neither transfer passes noninferiority. Graph attention and FIFO both require 53 operations. Independent contextual graph, correction, scope and downstream QA labels remain unavailable. These are reported results, not new measurements; different final populations must not be interpreted as longitudinal gains.

Prioritize compositional perception, precision of identity decisions, and grounded argument structure. Do not spend the cycle on broad dictionary retrieval, generic calibration sweeps, high-width model admission, or permanent ontology discovery. Retain alignment as a secondary, directly relevant experiment.

## 3. WP01 — Baseline and preregistration

Reproduce the 271-test baseline and selected cached fits. Audit native space ownership, channel capture, main loop, attention, PLN, transactions, journal, evidence withdrawal, chunk offsets and encoder contracts. Record exact revisions, dependency versions and assets. Freeze corpus splits, evaluation definitions, comparison families, budgets, candidate limits, resource admission and stop rules before final-label access. Separate authored engineering tests, independent component evaluation and independent full semantic evaluation. Do not reuse previously inspected final labels for model selection. Use source-disjoint and near-duplicate audited data; disclose pretraining overlap uncertainty. Commit protocol and selection/calibration locks before unsealing final labels.

## 4. WP02 — Contextual chunk selection

Retain overlapping/nested spans and discontinuous components. Distinguish entity mentions, nominal concepts, predicate triggers, arguments, event spans, clauses and propositions. Preserve exact Unicode character offsets, token mappings, message IDs and window coverage. Compare frozen Cycle 10 ranking, syntax, hierarchical ranking and role-aware ranking at matched budgets (32/64/96 proposals or preregistered equivalents). Preserve argument heads without silently increasing budget; report all emitted atoms separately from proposals. Evaluate precision, recall, exact/overlap F1, semantic coverage by type and cost. Entity-only gold does not evaluate proposition coverage. Avoid deleting nested spans merely because they overlap.

## 5. WP03 — Event-centered chunking

Build event/state/proposition candidates around evidence-bearing predicate triggers rather than classifying every pair of mentions. Support verbs, nominalizations, adjectival states, copulas, possessives, coordination, passive voice, embedded clauses and multiword predicates. Preserve unknown arguments and alternative parses. Distinguish event occurrence from event type, assertion from question, and hypothetical event from observed event. Do not invent missing agents or causes. Compare trigger-based generation against frozen pairwise candidate generation, reporting gold candidate coverage and candidate counts at matched budgets.

## 6. WP04 — Semantic roles and argument extraction

Evaluate existing dependency parser, rule-based predicate-argument extraction and a pinned local SRL model if legally available and resource-admitted. Audit model licenses, frame/role schema and offset alignment. Consider independently annotated PropBank, FrameNet, AMR or other suitable public resources only after verifying availability and split/license constraints. Keep native role vocabulary distinct from external benchmark labels; document mapping and unmapped cases. Evaluate trigger detection, argument spans, role labels, direction, missing arguments and event grouping. Run automatic and oracle substitutions for trigger, span, referent and role stages, including gold candidates with predicted labels and gold labels with automatic candidates. Do not claim a full contextual graph score from partial annotations.

## 7. WP05 — Native compositional atom contract

Implement typed native expressions for concepts, instances, events, propositions, role bindings, scope, source observations, competing hypotheses and support. Reuse existing contracts where possible; version changes and document migration or explicit incompatibility. Use stable IDs scoped to discourse and source occurrence; event identity is not event type. Support n-ary expressions or losslessly reified event structures with role labels. Preserve nesting and argument order where meaningful. A conceptual example:

```lisp
(Event repair-001)
(CandidateType repair-001 Repair)
(Role repair-001 Agent mechanic-001)
(Role repair-001 Patient cooling-system-001)
(PartOf cooling-system-001 jaguar-001)
(InContext message-001 repair-001)
```

Translate this to the actual verified PeTTa schema. All extracted claims must be attributed/scoped observations or proposals, not unconditional world facts. Keep executable source text inert. Distinguish semantic equivalence from identity of real-world events: two paraphrases can have equivalent normalized structure without referring to the same event. Preserve original text and provenance. Native readback and queries must prove the expressions exist; SQLite/journal/index may support recovery but cannot become a second semantic authority.

## 8. WP06 — Recognition versus identity commitment

Separate retrieval of candidate atoms from decisions to reuse, create provisional identity, or defer. Compare lexical, contextual, graph and fused rankings; include NIL/no-antecedent and ambiguous alternatives. Evaluate all occurrences, including missing spans and retrieval misses, not only eligible gold antecedents. Use explicit constraints for discourse scope, entity type, number, temporal compatibility and incompatible evidence; do not treat these as universal hard rules unless justified. Maintain reversible candidate links, avoid destructive union operations on uncalibrated scores, and prevent transitive false merges. Report top-k/MRR, identity precision/recall, false merges/splits, NIL accuracy, pair and cluster metrics with documented mention universe. Deduplicate annotations before locking; report ambiguous gold identities separately.

## 9. WP07 — Coreference precision

Use bounded antecedent retrieval, contextual similarity and structural compatibility; compare no-link, lexical, frozen Cycle 10, precision-oriented selective linking, and a pinned learned resolver if available. Evaluate precision-recall and coverage-risk curves, including pronouns, nominal references, same-name distinct entities and cross-turn corrections. Require source-scoped evidence for cross-discourse reuse. Separate tentative links from committed identity; absence of reliable calibration means no autonomous permanent merges. Include gold-mention and gold-antecedent oracles. Report both precision and recall at locked operating points, not only relative F1 gain.

## 10. WP08 — Relationship existence before predicate grounding

Use event/role structure and evidence spans to propose relationships. Factor relation existence and predicate interpretation; include NONE (no supported relation), UNKNOWN (supported relation but unresolved type), and abstention (insufficient evidence). Missing annotations are not certified negatives. Use verified explicit negatives or positive-unlabeled diagnostics with assumptions disclosed; do not fit calibrated existence probabilities without suitable labels. Compare frozen pairwise classifier, trigger/role candidates, existence-filtered classifier, and oracle substitutions under matched supervision. Report candidate coverage, existence precision/recall, predicate classification conditional on covered positives, end-to-end relation F1, direction errors and unsupported predictions. Preserve unmapped predicates and evaluate mapping coverage separately. No forced classification of every pair.

## 11. WP09 — Scoped provisional predicate discovery

Represent unfamiliar predicates and concepts with stable scoped IDs, source spans, argument signatures and candidate existing identities. Compare no creation, always create, alias reuse and contextual reuse. Test repeated unfamiliar predicates, synonyms, homonyms, role reversals and conflicting contexts. Never promote automatically to permanent ontology; do not merge on cosine alone. Keep evidence and proposed identity separate, support withdrawal and replay, and expose unresolved predicates to ordinary agent queries. Independently annotated identity quality is unavailable unless actually obtained; authored fixtures establish mechanics only.

## 12. WP10 — Contextual representations and rotations

Retain genuine Late Chunking: one full-context bidirectional encoding per window, then pool multiple overlapping spans and event/role features. Use pinned BGE-M3 and Mixedbread layer-24 contracts from Cycle 10; verify tokenizer, windows, overlap, pooling, normalization, precision and suffix/prefix sensitivity. For causal models use context-complete readouts as a separate contract, not token pooling with invisible suffix evidence. Build direction-sensitive relation features from ordered endpoints, predicate trigger, intervening/context pools and roles. Compare simple concatenation/difference/product, trigger-aware features and frozen 398D relation features; record exact feature dimensions and normalization. Test role swaps and paraphrases.

Scale exact-contract atom and relation alignment from 1k/5k to 10k/25k/50k paired observations only where exact distinct training populations and resource forecasts permit. Do not duplicate rows to reach a target. Fit Procrustes, ridge, frozen spectral treatment, identity (where dimensions permit), shuffled and random controls; compare both directions where feasible. Preserve native reference and source-only transfer with zero target query encodings. Evaluate held-out contextual antecedent and predicate retrieval, role direction and downstream atom proposal quality. No old incompatible maps; separate atom, event and relation contracts. Record rank, conditioning, affine offsets, seeds, map hashes and FP64 reference. Full-width common orthogonal rotation must preserve within-space cosine; do not claim coordinate changes improve native geometry. No broad high-dimensional sweep this cycle.

## 13. WP11 — AtomSpace-driven semantic composition

Use bounded native queries to retrieve existing concepts, event frames, role constraints and related observations as perception context. Compare empty, frozen, relevant, irrelevant and misleading knowledge under identical inputs. Preserve unknown alternatives and provenance; retrieved knowledge and transformed views must not become independent evidence for the same source. Test equivalent semantic structures across active/passive paraphrases, lexical substitutions and nominalizations; test non-equivalent controls with role reversal, negation, modality, temporal change and attribution. Compare normalized graphs up to scoped ID renaming, preserving direction and scope. Report graph precision/recall and query equivalence, not just embedding similarity. Do not merge distinct events solely because structures match.

## 14. WP12 — Anytime attention over events and propositions

Use existing Iter attention and budget mechanisms. Schedule unresolved event/role/identity decisions using task relevance, uncertainty, dependency impact and cost. Compare FIFO, local salience, frozen graph spreading and proposed event-aware scheduling at matched actual cost; include oracle priorities as diagnostic only. Measure quality versus operations, elapsed time, encoder passes and native queries. Charge feature construction, graph traversal and refinement; enforce fairness, bounded fanout/hops, cancellation and restart. Attention is not evidential support. Preserve valid partial atoms when budget expires. Evaluate independent task priorities if available; authored workload results remain mechanics diagnostics.

## 15. WP13 — Actual PLN and incremental revision

Use actual pinned PeTTa/PLN over contextual event/role expressions. Compare direct lookup, deterministic rules and PLN with identical observations, informative nonneutral rules and independently annotated queries where available. Do not treat neutral/no-edge graphs as a meaningful inference test. Keep PLN strength/confidence distinct from normalized candidate posteriors. Prevent duplicate/cyclic support, scope leakage and ungrounded promotion. Test correction of agent, patient, ownership, time, polarity and attribution; withdraw only affected support and dependent conclusions, preserve unrelated events and history. Compare retained state to fresh recomputation, exact replay and restart. Run actual main loop with deterministic mock for mechanics; live generative quality is separate and requires authorization if paid/external. Verify ordinary cognition can query the native space without copying claims into executable `&self`.

## 16. WP14 — End-to-end evaluation and publication

Primary comparison: frozen Cycle 10 versus event-centered compositional pipeline, with ablations for roles, identity policy, relation existence, native feedback and attention. Use identical input populations, budgets and available supervision. Evaluate actual inserted/read-back atoms and queries. Seek independent human contextual graph, paraphrase, scope, identity and correction annotations; do not manufacture independent gold using the evaluated system. If unavailable, report BLOCKED_ANNOTATION and use public component gold and authored diagnostics with explicit scope. Aim for 200 independently reviewed messages and 100 sequences, but do not claim these counts unless obtained. Report source grouping, denominators, missing outputs, exact/partial matches, multi-gold alternatives, and inter-annotator agreement if available. Freeze statistical plan before final access: paired source-cluster bootstrap (at least 2,000 replicates), multiplicity families and conservative rare-error bounds. Report absolute quality as well as gains. Do not select on final results.

### Proposed research gates (lock before final evaluation)

- Actual native atom insertion, query, ordinary main loop, correction and restart: mandatory engineering gates.
- Full contextual graph F1 and independent downstream query accuracy: each +5 percentage points versus frozen baseline, adjusted lower bound positive.
- Coreference: +5 points end-to-end F1 with precision improvement and no material recall degradation (predefine margin); report absolute precision and false merges. No automatic permanent commitment based on these gates.
- Relation candidate coverage: +15 points versus matched baseline; end-to-end relation F1 +5 points; report unsupported prediction rate.
- Paraphrase structure equivalence: improvement over baseline with no degradation on contrastive non-equivalent cases; lock numeric margins on development before final labels.
- Late Chunking: fewer forwards and task quality noninferiority within .01 on matched sufficiently powered cohort; charge full encoder and pooling costs.
- Cross-model transfer: target-native MRR noninferiority margin .05; secondary gain gate +.03 MRR versus strongest locked unconditioned baseline.
- Anytime: >=25% measured cost saving at comparable quality (margin .01), or preregistered quality gain at matched actual cost.
- Exact replay duplicates, unintended unconditional facts and unrelated atom loss: zero in specified fixtures; no population-zero-error claim.
- Retained/rebuilt semantic state: exact agreement in fixtures; numeric drift <=1e-10 where applicable. Do not claim posterior calibration if no calibrated posterior exists.

### Required executable scenarios

1. Mechanic repaired the Jaguar's cooling system; active/passive paraphrases preserve event roles.
2. Mechanic repaired car versus car repaired mechanic: role reversal is not equivalent.
3. Jaguar animal versus vehicle, with delayed disambiguating evidence; preserve alternatives.
4. Alice said the engine leaked; Bob denies it; preserve separate attribution and scope.
5. The mechanic might repair it / did not repair it / did she repair it?: no asserted repair event from modality, negation or question.
6. Actually my brother owned it: revise ownership without deleting overheating or garage events.
7. Novel predicate repeated and paraphrased; scoped provisional identity, no permanent promotion.
8. Two same-name entities and two distinct repair events: no false identity merge.
9. Budget suspension, concurrent replay, crash/restart, withdrawal and malicious executable-looking source text.

### Resource and reproducibility contract

Use cache-first execution and bounded local CPU experiments. Proposed limits: four-hour primary neural and eight-hour numerical windows, 16 GiB registered RSS, 6 GiB new artifacts, >=20 GiB free disk, <=5-second monitoring gap; verify actual host capacity and lock before starting. Do not reset deadlines or silently substitute smaller cells. Record exact admitted sizes, forecasts, failed attempts, unavailable assets, resource-blocked cells, sampled resource scope and unmetered local costs. Preserve partial immutable caches with checksums. No paid calls without explicit authorization.

Deliver `docs/semantic-perception/cycle-11-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md`, machine-readable data/encoder/selection locks, cell registry, per-method metrics, failure census, resource receipts, native atom/query receipts, and artifact hashes. Keep raw licensed data, credentials, weights and large caches outside Git. Run complete suite from fresh detached checkout, selected cached refits, cache-disabled fresh inference, corpus reconstruction, actual main-loop and native restart/replay tests. Distinguish reused environment from independent reinstall. Commit implementation and locks before final scoring, then results and verification. Push to verified fork branch without force; verify local HEAD, remote Git ref and GitHub API SHA agree, and working tree is clean. Report exact commit, tests, executed/failed/blocked/unavailable gates, costs and next decision. Never claim a gate passed because an experiment completed.

## Definition of done

A bounded, opt-in Iter perception loop that constructs native compositional contextual atoms, distinguishes candidate recognition from identity commitment, represents event roles and uncertain predicates, supports native queries and selective revision, and reports honest end-to-end and component evidence. Research failures and annotation blockers are valid outcomes; they are not permission to enable experimental defaults. The central question is whether contextual semantic chunking produces a more useful, faithful and revisable AtomSpace for cognition.
