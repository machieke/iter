# Cycle 9 — Contextual Semantic Atomization for the Iter Anytime Agent

## 1. Mission and execution contract

Repository: `machieke/iter`. Branch: `research/semantic-perception`. Frozen baseline: `c2967b19936703990921ece8641523efa64b96fa` (Cycle 8).

Implement and evaluate an actual natural-language-to-AtomSpace perception loop in Iter. The deliverable is not a vector index, dictionary classifier, JSON extraction demo, or detached Python graph. It is a contextual semantic hypergraph of actual atoms accessible to the existing agent and its reasoning machinery. Preserve all earlier research and negative results. Keep experimental defaults off until explicitly authorized.

Read the current architecture, channel, worker, attention, AtomSpace/PeTTa, PLN and perception code before choosing implementation details. Verify the baseline SHA and reproduce the reported 224 tests. Record actual runtime APIs and atom conventions in a committed architecture audit. The notation below is illustrative, not a claim about existing MeTTa syntax. Use the actual runtime's supported operations; do not introduce a parallel authoritative graph.

## 2. Research questions

- Can an incoming message introduce and activate useful concepts, instances, predicates and contextual relationships in actual AtomSpace?
- Does full-context encoding with overlapping semantic spans improve the quality and efficiency of those atoms over simpler chunking?
- Can existing atoms guide subsequent perception, concept reuse and contextual disambiguation?
- Can provisional atoms be refined under bounded computation without corrupting existing knowledge or duplicating identities?
- Can actual PLN and pattern matching use the resulting atoms to answer contextual queries and revise conclusions?

Primary endpoint: contextual atom graph quality and downstream query utility, not dictionary MRR. Retrieval and alignment remain supporting diagnostics.

## 3. WP01 — Baseline and architecture audit

Inspect actual entrypoints, atom insertion/query/removal semantics, spaces, type conventions, persistence, truth values, attention scheduling, channel return contract and existing perception modules. Identify reusable Cycle 1–8 code and limitations. Record whether native transactions, named spaces, dependency indexes and attention mechanisms exist. If an adapter is needed, implement it against the real runtime and verify it through actual queries. Never describe a mock as AtomSpace integration. Freeze baseline, protocol, data partitions, resource limits and gate definitions before final evaluation.

## 4. WP02 — Semantic identity and atom contract

Distinguish stable concept identity, occurrence identity, discourse referent, event/state instance, predicate identity, proposition, contextual assertion, evidence and interpretation hypothesis. A surface form is not a concept ID; identical text can refer to distinct concepts, and aliases can refer to the same concept. A mention is not automatically a world entity. Use source/message IDs and exact character offsets for occurrences, stable idempotency keys for ingestion, and explicit reference hypotheses for uncertain coreference. Do not merge referents merely because their vectors are similar.

Define a typed schema with versioned predicate signatures and argument roles. Support ordered/n-ary expressions, nested propositions, negation, modality, attribution, temporal scope, quotation and unknown fields. Distinguish a speaker's claim from verified world knowledge. Unknown scope must not silently become affirmative. Store raw vectors outside AtomSpace if needed, with typed atom references to immutable model/representation identities. AtomSpace is authoritative for semantic identity, relationships and evidence state.

Illustrative expressions (adapt to actual runtime):

```lisp
(Concept Vehicle)
(Concept Animal)
(Occurrence occ-1 msg-1 span-1)
(Referent ref-1)
(RefersTo occ-1 ref-1)
(CandidateType ref-1 Vehicle)
(CandidateType ref-1 Animal)
(Event event-1)
(InstanceOf event-1 Overheating)
(Participant event-1 ref-1)
(InContext msg-1 (Participant event-1 ref-1))
(Support evidence-1 hypothesis-1)
```

The example does not authorize asserting unverified facts. Represent candidates and attributed claims using the actual runtime's safe contextual encoding, with query tests proving that they do not leak into unconditional inference.

## 5. WP03 — Hierarchical contextual semantic chunk discovery

Implement an occurrence lattice, not a forced partition. Include overlapping/nested entity spans, multiword concepts, predicate heads, arguments, event/state spans, propositions and larger discourse units. Retain discontinuous spans where supported; otherwise explicitly represent component spans. Preserve source text offsets through Unicode/tokenizer normalization. Use existing dependency/SRL/NER adapters and compare with fixed windows, sentence boundaries, syntactic spans and embedding boundary methods. Candidate spans must be generated from available input, not gold final annotations. Measure missed spans, overgeneration, nesting, discontinuity, coverage and cost. Chunk identity must not depend on embedding model.

## 6. WP04 — Context-complete encoding and Late Chunking

Encode the message or declared context window once with an eligible bidirectional encoder; pool contextual token states over each selected span. Implement mean pooling with prefix sums for contiguous spans, plus explicit head/attention pooling controls. Exclude padding/special tokens. Record exact model revision, layer, tokenizer, context window, normalization, pooling and dtype. Handle long input with declared overlapping windows and context truncation metadata. Measure suffix/prefix sensitivity, padding invariance, target-switch behavior, span alignment and context leakage. Causal token states cannot see later evidence; use a separately labeled context-complete target readout when necessary, counting each extra forward. Never call marked-target independent encoding Late Chunking. Compare isolated-span encoding, whole-message vectors and single-pass contextual pooling at matched spans. Report encoder passes, tokens, pooling work, latency and memory.

## 7. WP05 — Grounding and provisional atom creation

Query existing concept and predicate atoms using aliases, native vector views and optional frozen spectral maps. Return candidate IDs, scores, provenance and explicit unknown alternatives. Create provisional concepts/referents when necessary in a scoped namespace; do not require a confident dictionary match to represent a message. Reuse known identities when supported, otherwise preserve alternatives. Separate provisional creation from permanent ontology promotion; automatic promotion remains disabled. Define deduplication, merge/split proposals, aliases and versioning without destructive rewrites. Test repeated ingestion, paraphrases, homonyms, unseen terms and distinct entities with the same name. Measure false reuse, duplicate creation, missed creation and identity stability.

## 8. WP06 — Predicate and argument construction

Build actual contextual expressions from chunks and candidate predicate signatures. Support n-ary events, role direction, entity/event distinction, shared referents, nested propositions and explicit uncertainty. Use constrained occurrence-ID selection where appropriate; schema validity is not semantic correctness. Compare conservative parsing, learned extraction where feasible, and gold-input oracle stages. Record candidate pair coverage before classification, and evaluate end-to-end including missed occurrences. Avoid treating absent relationships as negative evidence under open-world semantics.

## 9. WP07 — Context, evidence and safe insertion

Implement a typed perception delta: message identity, added occurrences, provisional atoms, contextual expressions, evidence/support IDs, hypothesis changes, withdrawals and dependencies. Validate before applying; use native transactions if available, otherwise a recoverable journal and idempotent application with explicit partial-failure semantics. Verify actual AtomSpace readback, not only serialized output. Separate observation, interpretation and inference namespaces or equivalent typed wrappers. Support source attribution, polarity, modality, temporal validity and reported speech. Preserve original channel response. No untrusted text may execute as MeTTa code; construct typed expressions via safe APIs, never interpolate raw text into executable forms.

## 10. WP08 — Competing interpretations and uncertainty

Maintain candidate distributions per referent/predicate where justified, with separate missing-inventory, ambiguity, evidence sufficiency and extraction/retrieval failure indicators. Do not force these indicators to be mutually exclusive. Scores are not probabilities without calibration; uncalibrated hypotheses must be marked accordingly. Convert calibrated posteriors to evidence relative to the fitted prior when appropriate. Overlapping spans and repeated contextual snapshots share provenance and must not be multiplied as independent evidence. Keep PLN strength/confidence distinct from normalized candidate posterior. Preserve unresolved atoms as legitimate intermediate states.

## 11. WP09 — AtomSpace-driven perception

Implement a feedback loop: retrieve existing concepts, predicate signatures, local relations and relevant episodes; use them to propose spans, candidate identities and contextual relationships; insert revised hypotheses. Bound neighborhood expansion, depth and fanout. Prevent self-confirmation: distinguish prior knowledge, current observations and derived support; a conclusion cannot become independent evidence for itself. Compare empty-context, frozen knowledge and relevant prior-context arms with identical messages and compute budgets. Include irrelevant and misleading knowledge controls. Measure whether existing atoms improve chunk boundaries, identity reuse, relationship accuracy and query answers.

## 12. WP10 — Embedding views and rotations

Reuse Cycle 8 multi-view identity contracts. Native, conditioned and transferred vectors reference the same symbolic IDs but remain distinct typed representation spaces. Test frozen successful spectral treatments on contextual chunk retrieval and atom reuse, not another broad dictionary sweep. Compare native retrieval, alias retrieval and source-only transfer with identical inventories; count target query forwards (zero in source-only arms). Record misses and false merges. Preserve full-width orthogonal invariance checks and FP64 reference. High-width research is secondary and separately budgeted; do not block atomization on 4096D availability or relax prior padding gates.

## 13. WP11 — Anytime attention and refinement

Integrate with the actual Iter scheduler/attention mechanisms after auditing their contracts. Stage 0 registers message and occurrences; stage 1 creates provisional atoms and cheap hypotheses; stage 2 adds contextual expressions; stage 3 selectively retrieves/disambiguates; stage 4 reasons and revises. Every completed stage leaves a valid queryable state. Use explicit budget/deadline, resumable work items, stable IDs and cancellation. Prioritize task relevance, uncertainty, contradiction, dependency fanout and expected utility per cost; compare against FIFO and fixed-stage controls. If attention accumulators exist, reuse their semantics; otherwise expose a compatible opt-in adapter rather than claiming existing integration. Measure quality versus time/operations, starvation, suspension/resume, and real worker overhead. Do not claim hard real-time guarantees from cooperative cancellation.

## 14. WP12 — Actual PLN and contextual queries

Run actual pinned PeTTa/PLN against the atoms constructed by the perception pipeline. Compare direct pattern matching, relational compatibility and PLN with identical observations and inventories. Include informative nonneutral relations and queries requiring multiple contextual links; a neutral graph is not a reasoning utility test. Separate gold-atom oracle and automatic atoms. Evaluate support provenance, repeated evidence, conflicting claims, scoped negation, alternative hypotheses, temporal updates and withdrawal. Test that attributed claims do not become unconditional facts. Compare retained-state inference against fresh rebuild after correction. Use the existing bridge where possible; report exact runtime revision and query traces. Do not substitute Python inference for actual PLN.

## 15. WP13 — Incremental atom revision

On new messages, preserve stable concept and referent IDs where warranted, add new evidence, supersede only affected contextual assertions and invalidate dependent conclusions. Keep historical claims queryable with their original context. Retraction removes support, not unrelated shared atoms. Handle out-of-order delivery, duplicate messages, correction, speaker disagreement, deletion and restart. Compare incremental updates with a full recomputation oracle over identical evidence; measure atom churn, affected dependencies, update time, persistence time, fanout and replay drift. No blanket O(1) claim. Test concurrent updates and failure recovery. A correction of ownership must not delete unrelated overheating or garage events.

## 16. WP14 — End-to-end benchmark and ablations

Build a fresh source-disjoint evaluation with message sequences, acceptable chunk lattices, concept/referent identity mappings, contextual expressions, evidence scope and downstream questions. Use existing human-annotated resources for the components they actually label; obtain independent human review where available. Target 200 independently reviewed messages and 100 multi-turn sequences, with ambiguous, multiword, novel, negated, modal, attributed, contradictory and corrected examples. These are proposed targets, not claims of available data. Authored fixtures are mandatory engineering tests but not independent semantic gold. If review is unavailable, report the semantic gate blocked and run bounded component diagnostics; never call generated annotations independent human gold. Freeze graph equivalence rules, annotation agreement, split hashes, gold alternatives and scoring before final release. Score graph structure modulo permissible instance-ID renaming, preserving role direction, scope and identity constraints. Do not reward redundant atoms as extra recall.

Compare A whole-message embedding, B fixed windows, C syntactic chunks with independent encoding, D same spans with Late Chunking, E hierarchical contextual chunks, F E plus AtomSpace feedback and incremental memory, G F plus anytime refinement and actual PLN. For meaningful comparisons use a shared atom construction/query backend; report any representation that cannot support a required output as such. Include current Iter baseline, gold-span, gold-referent, gold-relation and gold-atom oracle substitutions. Isolate component effects with matched inputs and budgets; compare full-prefix recomputation against incremental updates with the same observation quality. Include an actual agent/channel execution receipt, not only offline replay.

Primary metrics: typed atom/relationship precision, recall and F1; semantic coverage; context/attribution/polarity fidelity; referent and concept identity accuracy; duplicate/false-merge rates; downstream contextual query accuracy; correction accuracy; quality-cost curves. Secondary metrics: span exact/overlap F1, retrieval Recall@K, MRR, calibration, abstention and latency. Report denominators, per-type scores, failed inputs and unknown/unresolved strata. Use paired source/dialogue clustered intervals, prespecified multiplicity families and conservative rare-error bounds. No cross-cycle population comparison as longitudinal evidence.

## 17. Mandatory acceptance gates (proposed; lock before final evaluation)

Engineering gates: actual AtomSpace insertion and readback; actual agent channel integration; zero duplicate atoms on exact replay; zero unintended unconditional facts in scoped safety fixtures; zero unrelated atom loss on correction fixtures; retained-state/rebuild agreement and posterior replay drift <= 1e-10; clean restart/cancellation and original channel response preservation. All must pass before any default change is considered.

Research gates: hierarchical contextual atomization improves typed graph F1 by >= 5 percentage points over the strongest development-selected simple baseline, with paired lower confidence bound > 0; downstream contextual query accuracy improves by >= 5 points with lower bound > 0; Late Chunking reduces encoder passes on matched multi-span inputs while graph F1 noninferiority lower bound >= -0.02; AtomSpace feedback improves identity/relationship quality with lower bound > 0; incremental correction is noninferior to matched recomputation (margin 0.02) and reduces measured update cost; anytime policy improves quality at matched cost or saves >=25% cost at quality margin 0.02. Report all failures and unavailable gates. Do not change thresholds after seeing final labels. Calibration targets from prior cycles remain secondary; no autonomous grounding or ontology promotion on failed calibration. If sample sizes cannot support a gate, mark inconclusive rather than claiming success.

## 18. Required executable scenarios

1. `My Jaguar was overheating yesterday, so I took it to the garage.` Create an occurrence, provisional referent, competing vehicle/animal type hypotheses, attributed ownership, overheating event, temporal relation and garage-visit event with shared referent. Do not infer more than the message supports without labeled derived evidence.
2. `Actually, it belonged to my brother.` Resolve or retain ambiguity of `it`; supersede ownership support only when warranted. Preserve prior message and unrelated event atoms.
3. `The jaguar stalked its prey.` Distinct discourse context; do not merge with the vehicle referent merely by surface form.
4. `I don't think the engine is leaking.` Preserve negation/modality scope; do not assert an unconditional leak or its negation.
5. `Alice said the engine was leaking, but Bob disagreed.` Keep separate attribution and conflicting evidence.
6. Novel concept with no inventory alias: create scoped provisional representation and retain uncertainty.
7. Repeat message, restart mid-stage, cancel, resume, and withdraw evidence. Verify actual runtime state and query outputs.

For each scenario publish source text (authored fixtures only), chunk spans, atom delta, actual queried atoms, evidence provenance, before/after query results, budget and failures. Include negative and adversarial input tests for unsafe executable text.

## 19. Resource and execution priorities

Priority A: actual runtime audit, atom contracts, safe insertion, channel integration and executable scenarios. Priority B: chunking and Late Chunking comparisons, identity reuse and revision. Priority C: independent semantic evaluation, feedback and actual PLN utility. Priority D: optional alignment/high-width work only if A–C are not displaced. Reuse verified caches where representation contracts match. Propose a feasible CPU/time/RAM/disk plan before execution, retain absolute deadlines and immutable resumable shards. No paid API/GPU, private-data transmission, service deployment or restricted-license use without explicit authorization. Preserve blocked cells, failed attempts and measured resource scope. Do not spend the cycle on another broad embedding sweep.

## 20. WP15 — Publication and reproducibility

Deliver code, tests, typed schema, architecture audit, executable examples, protocol, selection/calibration locks, graph evaluation metrics, query traces, ablation results, resource receipts, failure census, package matrix and reproduction guide under the repository's existing conventions (research reports under `docs/semantic-perception/`). Keep raw licensed data, credentials, weights and large caches outside Git. Provide a clear distinction between actual runtime execution, authored fixtures, independent semantic evaluation, and blocked work. Include exact commands and versions. Run the entire regression suite and fresh-checkout validation, including actual AtomSpace readback, channel and PLN checks. Verify artifact hashes and selected fresh inference/refits where relevant; disclose reused environments and caches.

Commit the protocol before experiments; commit implementation and locks before final evaluation; commit results and validation after execution. Push to the verified fork remote for `machieke/iter`, branch `research/semantic-perception`, without force or history rewriting. Verify local HEAD, remote Git ref and GitHub API SHA agree, and working tree is clean. If push or verification fails, report it explicitly rather than claiming publication. Do not merge into master or enable experimental defaults. Final summary must state whether actual atoms were created and queried, whether semantic quality gates passed, and exactly what remains blocked.

## Definition of done

A bounded, reproducible Iter execution receives natural language, discovers contextual semantic chunks, creates/reuses actual concept and instance atoms, constructs attributed contextual relationships, exposes them to actual AtomSpace queries and PLN, and revises affected hypotheses under an anytime budget. A negative research result is acceptable; a detached vector/JSON benchmark is not a substitute for this integration deliverable. The agent's semantic substrate is AtomSpace, not embeddings.
