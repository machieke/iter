# Cycle 10 — Contextual Atom Discovery and Relationship Grounding

## Mission

Repository: `machieke/iter`; branch: `research/semantic-perception`; publication remote: `fork` if verified to point to machieke/iter. Frozen baseline: `81598b8` (resolve and record full SHA before work).

Implement and evaluate natural-language perception as an anytime process that creates, recognizes, reuses, connects, activates and revises actual atoms in PeTTa. AtomSpace is the semantic authority. Embeddings are perception/indexing aids, not symbolic identity or independent evidence. Do not turn this cycle into another dictionary retrieval benchmark.

Read the Cycle 9 architecture audit, atom contract, protocol, results, agent receipt and reproduction guide in `docs/semantic-perception/`. Preserve Cycles 1–9, all negative results and experimental defaults. Cycle 9 reports 245 tests, actual native insertion/query/PLN/restart, 16 contextual forwards versus 1,531 isolated or 192 batched, weak coreference, no automatic Wikidata mapping, unavailable calibration and incompatible old rotation contracts. Treat these as reported baselines, not independently replicated facts until verified.

## WP01 — Baseline and preregistration

Resolve branch and remote, inspect current code and tests, reproduce the baseline suite and actual channel/worker/PeTTa receipts. Audit `receive_channel`, `invoke_tool`, `&self`, `&iter-perception`, attention interfaces, native transaction/journal and PLN contracts. Record exact runtime revisions, dependencies and model assets. Commit protocol before new final evaluation. Freeze source-grouped train/development/calibration/final partitions, metrics, resource admissions and selection rules. Prior exposed examples are regression fixtures only.

## WP02 — Connect perception to ordinary cognition

Retain one authoritative native semantic store; do not introduce a parallel authoritative Python graph. Determine whether native shared space access or an explicit typed bridge is compatible with Iter's main cognitive loop. Expose bounded contextual pattern matching, active atom retrieval, evidence inspection and refinement through existing cognitive interfaces. Avoid copying claims into unconditional `&self` facts. Demonstrate ordinary agent operations consuming actual contextual atoms, not just manually invoking a standalone diagnostic. Preserve original channel response, source identity, isolation and cancellation. Document any necessary bridge and its limitations.

## WP03 — Contextual chunk selection

Use one full-context bidirectional encoder pass per eligible window; pool overlapping/nested spans from contextual token states. Preserve exact Unicode character offsets, token alignment, discontinuous spans, window identity and source provenance. Compare frozen syntactic proposals, hierarchical proposals, learned or deterministic span ranking, redundancy-aware selection and fixed-window controls. Do not equate nested spans with duplicates. Keep concept, entity, event, predicate, argument and proposition roles distinct. Evaluate recall, precision, macro F1, semantic coverage, proposal count, nesting and cost at matched span budgets. Test suffix/prefix evidence and window boundaries. Separate actual Late Chunking from marked-target re-encoding. Reuse Cycle 9 BGE layer-24 contract where appropriate.

## WP04 — Atom recognition and reuse

Define occurrence IDs, discourse referent IDs, persistent concept IDs, predicate IDs and contextual assertion IDs as distinct types. Use stable canonical serialization and idempotent event IDs. Retrieve candidate atoms from native indexes, aliases, contextual vectors and graph neighborhoods; preserve UNKNOWN and unresolved alternatives. Compare lexical, native embedding, graph-assisted and fused retrieval. A high cosine is not identity; do not merge entities merely because names match. Record retrieval miss versus incorrect recognition. Repeated mentions of one entity may share a referent only with supported links; same-name entities in distinct discourses remain separate. Use actual native queries to verify identity and provenance.

## WP05 — Provisional concept and predicate discovery

Permit scoped provisional atoms when no existing candidate is adequate; never automatically promote to permanent ontology. Separate provisional identity from proposed type, synonymy, equivalence and predicate semantics. Track support, candidate aliases, source occurrences, competing identities and lifecycle (proposed, active, superseded, withdrawn). Preserve history and dependency invalidation. Evaluate novel terms, paraphrases, homonyms, repeated novel concepts and misleading near-neighbors. Compare no-creation, always-create, alias reuse and contextual reuse controls. Measure duplicate creation, false merges, false splits and provisional reuse. No arbitrary calibrated thresholds without data.

## WP06 — Contextual relationship representations

For ordered spans a,b in context H, test relation features from the same contextual encoding: concatenated span pools, signed difference, elementwise product, intervening-token pool, predicate/head pool and argument-role features. Use typed direction-sensitive representations; compare reversed endpoints, negation, modality, attribution, distractors and paraphrases. For n-ary events preserve role-labeled arguments instead of reducing every event to pairwise edges. Compare lexical/dependency baseline, relation prototypes, matched-supervision linear classifiers and optional local learned scorer. Use gold endpoints first to isolate classification, then automatic endpoints for end-to-end evaluation. Include NONE/UNKNOWN/unsupported predicate; absent annotation is not automatically a negative. Relation embeddings propose candidates, not facts or independent evidence. Report forward counts, pair generation costs and memory; avoid unrestricted quadratic pair enumeration by bounded candidate generation with recall accounting.

## WP07 — Contextual coreference

Separate mention detection, candidate antecedent generation, linking and clustering. Compare existing heuristic, local learned resolver if available, and contextual atom compatibility using type/event/role/temporal evidence. Include no-link and unresolved alternatives, cross-turn references, pronouns, corrections, same-name distractors and speaker changes. Prevent circular support: a hypothesized referent cannot independently confirm itself through derived relations. Evaluate gold mentions, automatic mentions and gold antecedent candidate oracles separately; report pairwise precision/recall/F1 and standard cluster metrics where annotations support them. Preserve unmatched endpoints in end-to-end denominators.

## WP08 — Predicate grounding and contextual graph construction

Audit existing English predicate schema against benchmark relations. Establish a versioned, explicit mapping with direction, domain/range and provenance; do not silently equate unrelated predicates. Report unmapped relations and coverage. Evaluate native-schema contextual graphs separately from mapped Wikidata diagnostics. Build actual native role/event/predicate expressions with source, context, polarity, modality, attribution and temporal qualifiers. All extracted claims are observations/hypotheses unless explicitly authorized as facts. Treat executable-looking text as inert data. Include nested quotation, conditional, negation and contradictory reports. Query inserted graphs to verify structural and semantic fidelity. No untrusted source expression evaluation.

## WP09 — Contract-compatible Late Chunking rotations

Old layer-12 first-target maps are incompatible with Cycle 9 layer-24 pooled views. Fit only exact matched contracts: model revision, layer, tokenizer, windowing, span pooling, normalization, dtype and preprocessing. Start with feasible independent bidirectional encoders, matched spans and source-disjoint pairs. Compare native retrieval, identity where meaningful, orthogonal Procrustes, ridge, frozen spectral conditioning and shuffled/random controls. Test source-only atom and predicate retrieval with zero target query encodings. Separate entity/concept/relation spaces; never assume one map serves all. Measure functional atom reuse and relation candidate recall, not only reconstruction. Use 1k/5k pilots; admit larger exact cells only after measured resource forecasts. High-dimensional experiments are optional separately budgeted work, not the primary deliverable. No incompatible-map fallback or fabricated transfer results.

## WP10 — Attention spreading

Audit and reuse existing Iter attention machinery rather than creating a disconnected scheduler. Activate atoms from incoming occurrences, propagate bounded attention over typed contextual edges and prioritize unresolved or task-relevant hypotheses. Keep attention distinct from truth/confidence/posterior. Define decay, fanout, hop limits, cycle handling, provenance and starvation protection. Compare FIFO, local salience, graph spreading and oracle priorities at matched operation and wall-clock budgets. Measure task-query utility versus cost, activation locality and fairness. Avoid treating repeated correlated paths as new evidence. If actual attention interface is absent, document and implement the smallest compatible opt-in adapter.

## WP11 — PLN contextual graph completion

Use actual pinned PeTTa/PLN over native atoms produced by perception. Compare direct lookup/no reasoning, deterministic relational rules, and PLN with identical observations, candidates and budgets. Include informative nonneutral relations, multi-hop queries, conflicting evidence, unknowns, withdrawal and recomputation. Distinguish derived suggestions from asserted facts. Truth-value strength/confidence is not a normalized candidate posterior. Authored constants are mechanics only. Report edge counts and informative cohort coverage; zero-edge graphs cannot establish inference utility. Verify provenance and no double counting of correlated observations or rule paths. Compare retained-state results against full rebuild after correction.

## WP12 — Complete Iter Anytime Agent loop

Exercise the actual main loop with a deterministic local/mock external model transport if necessary; explicitly distinguish real loop execution with mocked model responses from live generative quality. No paid calls without authorization. Use receive_channel, ordinary cognitive selection, actual native query, attention/refinement, PLN, response construction and subsequent correction. Demonstrate budget suspension/resume, cancellation, restart, exact replay and multi-sender isolation. Ensure atom updates are atomic, idempotent and recoverable; preserve unrelated claims and history. Record stage-level traces, actual query results, atom deltas, source stamps and costs. Do not claim hosted LLM execution unless it actually runs.

## WP13 — Evaluation and acceptance

Primary endpoint: contextual atom graph quality and downstream cognitive utility, not dictionary MRR. Evaluate independently annotated contextual messages and sequences if available; target 200 messages and 100 correction/coreference sequences, with source-disjoint splits and independent review. Do not manufacture human gold. Existing Re-DocRED or other lawful human annotations may support narrow component diagnostics; document schema and scope limitations. Authored Jaguar and adversarial fixtures establish mechanics only. If independent contextual labels are unavailable, mark full semantic gates BLOCKED_ANNOTATION and still deliver the integrated implementation and component diagnostics.

Use matched controls: frozen Cycle 9, improved chunking alone, contextual recognition, provisional discovery, relation representations, coreference, graph feedback, attention and PLN; ablate one component at a time. Include gold span, gold referent, gold relation and full gold atom substitutions. Measure exact and mapped graph precision/recall/F1, identity errors, relation direction/roles, contextual fidelity, query accuracy, revision locality, cost and coverage. Report micro/macro denominators and missing/failed inputs. Use paired source/dialogue-cluster bootstrap (2,000 replicates), multiplicity families and conservative rare-error bounds. Lock selection/calibration before final labels. No post-final threshold tuning.

Proposed gates (lock before evaluation):

- Actual native atom insertion, ordinary agent loop query and correction/restart: mandatory engineering checks.
- Contextual typed graph F1 and downstream query accuracy: >=5 percentage-point gain versus frozen matched baseline with positive adjusted lower bounds.
- Coreference and relation F1: >=5 percentage-point gain on eligible independent component cohorts; report gold-endpoint and end-to-end separately.
- Provisional reuse: improved false-split/duplicate rate without increased false merges on independently labeled cases; exact replay duplicates zero in fixtures.
- Late Chunking: fewer forwards at comparable representation/task quality; measure actual wall time and token counts.
- Contract-matched transfer: target-native noninferiority margin .05 MRR plus atom/predicate candidate recall; secondary, not required for native atom construction.
- Anytime attention: >=25% measured cost saving at comparable query quality (margin .01), or >=5-point quality gain at matched cost.
- Revision: exact retained/rebuilt graph agreement, zero unrelated atom loss and zero unintended unconditional facts in scoped fixtures; report uncertainty, not population guarantees.
- Replay posterior drift <=1e-10 where calibrated posteriors exist; otherwise report score/state drift and mark calibration unavailable. Do not call uncalibrated scores probabilities.

## WP14 — Reproducibility, resources and publication

Use cache-first execution and bounded local CPU experiments. Propose and lock feasible absolute neural/numerical windows, RSS/disk limits and verification reserve before execution; retain measured admission forecasts, monitor gaps and failed attempts. No API/GPU spend, private data transmission, deployment, force push or permanent ontology promotion without explicit authorization. Keep experimental defaults off. Do not silently substitute smaller runs for blocked cells. Preserve earlier artifacts and negative results.

Deliver `docs/semantic-perception/cycle-10-protocol.md`, architecture/contract audit, implementation decisions, data/encoder/selection/calibration locks, results, package matrix, reproduction guide, machine-readable metrics, cell/failure/resource registries, native agent receipts, atom delta/query traces and artifact hashes. Keep raw licensed data, weights, credentials and large caches outside Git. Include executable regression tests for all new contracts and failure paths. Run full suite from fresh checkout, fresh cache-disabled inference samples, native replay/rebuild, selected refits and corpus/hash checks. Disclose reused assets and any non-independent validation.

Commit protocol and implementation milestones, commit final reports and tests, push to verified `fork/research/semantic-perception` without force. Verify local HEAD, remote Git ref and GitHub API full SHA agree; confirm clean working tree. Report exact commit, tests, completed/failed/blocked/unavailable gates, costs and links. If publication fails, report it explicitly; never claim success from local commit alone.

## Definition of done

A real opt-in Iter perception/cognition loop can construct and query contextual native atoms, propose/reuse provisional concepts and predicates, connect contextual relationships, allocate attention, and revise affected support. Independent quality gains are research outcomes, not guaranteed deliverables. If annotations, compute or runtime contracts block a gate, preserve the implementation and honestly report the blocker. Do not enable autonomous grounding or permanent ontology promotion merely because engineering fixtures pass.
