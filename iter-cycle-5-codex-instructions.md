# Iter / Omega Semantic Perception — Cycle 5

## Codex execution brief

**Repository:** `machieke/iter`  
**Branch:** `research/semantic-perception`  
**Frozen baseline:** `84d73ba` (resolve and record full SHA)  
**Objective:** Context-complete semantic perception, experiential prototypes, cross-model interoperability and incremental probabilistic grounding.

Execute the following 13 work packages as a consolidated research cycle. Preserve previous negative results and experimental defaults. Positive findings are not mandatory; rigorous evaluation and transparent reporting are. Do not deploy services, enable autonomous grounding, transmit data to external APIs or incur paid API costs without explicit authorization.

## 1. Baseline and rationale

Cycle 4 reported 133 passing tests, three of six 1024D transfer directions meeting noninferiority, no established residual improvement, and no policy meeting the known-commitment risk/coverage gate. Nine unknown policies passed aggregate targets largely because of empty-alias cases. Gold correction gains were observed on authored fixtures, not natural dialogue. Actual PeTTa/PLN inference and worker wiring were exercised. Native 2560D experiments were bounded to 5k observations; 4096D and high-width 50k experiments remain open.

The key failure is causal context visibility: Qwen target-token states cannot see suffix evidence. The inventory audit found 900 identical-head groups covering 4,952 prototypes whose selected Qwen states were nearly identical within groups. Reverse transfers into Qwen were particularly weak. This is a plausible contributor, not a proven complete explanation of asymmetry. Training-example prototypes improved MRR and macro sense accuracy but used supervised labels. Cycle 5 must isolate these effects.

Read `docs/semantic-perception/cycle-4-results.md`, `cycle-4-package-matrix.md`, `cycle-4-protocol.md`, `cycle-4-reproduction.md`, the cell registry and original specification before changing code.

## WP01 — Freeze baseline and preregister

- Resolve baseline SHA, inspect branch and remote, run all baseline tests and reproduce selected Cycle 4 fits with existing verified assets. Record environment, model revisions, dataset hashes, licenses, hardware, available storage and compute.
- Preserve the invalid Cycle 4 scoring attempt and repair record. Add source-qualified immutable IDs, uniqueness and exact label coverage assertions before any scoring. Fail closed on collisions.
- Preregister primary comparisons, datasets, selection rules, sample sizes, thresholds, multiplicity correction, resource ceilings and stopping rules. Commit protocol before evaluation; lock selected configurations before opening final labels. Prior inspected datasets are development/regression only, not fresh confirmatory holdouts.
- Create a cell registry with planned, completed, failed, blocked, deferred and unauthorized statuses. Never substitute a smaller experiment silently.

## WP02 — Context visibility eligibility

Implement architecture-aware capability contracts for causal, bidirectional and opaque encoders. Record tokenizer, revision, layer, pooling, prompt, target offsets, attention direction, normalization, dimension and context budget in the semantic-space ID.

Build paired interventions: prefix-only clue, suffix-only clue, neutral clue, irrelevant clue, negated clue, competing clue, correction, identical target at different positions, multiword target, multiple occurrences, truncation and padding. Use controlled matched-position templates where possible; distinguish position changes from evidence changes.

For each view measure raw vector change, cosine distance, sense margin change, paired retrieval accuracy and irrelevant-clue sensitivity. Verify causal invariance as a negative control. A representation must structurally access the relevant context and demonstrate useful sensitivity on development before eligibility for the primary grounding track. Mere nonzero vector change is insufficient. Preserve ineligible views as diagnostic baselines. Do not modify a pretrained attention mask and call it native behavior.

Audit every inventory for identical/near-identical prototypes, ties, same-head sense separation and context visibility. Include identical-head definitions with disambiguating content before and after the head.

## WP03 — Target-conditioned contextual readout

Implement a backend-neutral `TargetReadoutEncoder` alongside existing native token pooling. Example carrier:

```text
Context: The Jaguar is a large feline native to the Americas.
Target occurrence: Jaguar
Semantic readout:
```

Identify the exact occurrence with offsets and escaped delimiters. For causal models extract the state of a final readout token or supported final embedding after all context and target identification. Do not introduce untrained special tokens without a separately evaluated training protocol. Use documented model instructions and pooling where applicable. Compare final token, EOS, target repeated after context, final-output embedding and bidirectional span pooling. Include target-free whole-message and isolated-target controls. Test multiple target occurrences, Unicode, prompt injection-like content as inert data, long context and truncation. Preserve provenance and native vectors.

A readout is not guaranteed to isolate a target merely because it sees the context. Test target switching in the same sentence and compare different target senses. Measure per-span forward passes and batching; do not describe repeated target-conditioned inference as single-pass late chunking. Cache by exact context, occurrence and space ID.

## WP04 — Marked-target and specialized embeddings

Complete local marked-target experiments deferred in Cycle 4. Compare native bidirectional late chunking, causal token pooling (negative control), target-conditioned readout, documented final embedding on marked context and target-free final embedding. Fit separate maps for each representation contract; never reuse an incompatible transform.

Primary local models: Qwen3-Embedding-0.6B, BGE-M3, mxbai-embed-large-v1 (1024D); frozen BERT/RoBERTa/MPNet 768D controls. Evaluate Qwen3-Embedding-4B (2560D), Qwen3-Embedding-8B (4096D), E5 Large, Jina and Voyage local candidates only when verified compatible and resources permit. Verify actual dimensions, licenses, revisions and documented output capabilities. Related Qwen models are not independent families.

Commercial OpenAI, Gemini, Cohere and Voyage adapters remain optional and authorization-gated. Mock transport tests do not establish live quality. If authorized, record cost caps, privacy constraints, exact endpoint/version, returned dimensions, query/document modes and quotas. Keep provider-native contextual chunk outputs distinct from marked-target and native token representations. Deliberately compatible provider spaces may serve as identity positive controls, not evidence for independently learned rotation.

## WP05 — Experiential concept memory

Compare definition-only, single labeled training exemplar, centroid, multiple exemplars, clustered prototypes and hybrid definition/experience inventories. Use matched training-label budgets (e.g. 1/5/10/25 examples per sense), identical candidate inventories and fixed retrieval rules. Include lexical-frequency and supervised classifier controls with equal label access. Measure prototype dispersion, ambiguity, support counts, source diversity, retrieval cost and hubness. Avoid evaluation examples in prototype construction, including near duplicates.

Implement persistent concept IDs, aliases, prototype versions, provenance, source reliability and explicit withdrawal. Test prototype updates with conflicting evidence and poisoned/mislabeled observations. Keep supervised, weakly supervised and unsupervised tracks separate. Unknown observations may be buffered but never automatically promoted. Evaluate whether experiential prototypes transfer across models without target query inference. Distinguish concept-level retrieval from same-instance matching.

## WP06 — Full-dimensional alignment

After representation eligibility and development selection, fit full-native-width maps for all six directed primary 1024D pairs. Use nested 1k/5k/10k/25k/50k paired observations and three grouped seeds for primary eligible views, subject to declared resources. Reuse verified cached data only when representation contracts match. Keep frozen 768D controls and selected 16/128/512/768D compression controls; do not repeat every old sweep without justification.

Compare centered and uncentered orthogonal Procrustes, proper rotations, affine scale, ridge and rectangular semi-orthogonal maps. Use float64 fitting, diagnose rank, effective rank, singular spectrum, conditioning, orthogonality and tie sensitivity. Include identity (compatible spaces only), random, shuffled-pair and independent native score fusion controls. Compare matched query-encoder counts and label budgets. Source-only transfer must use zero target query encodings. Evaluate fixed target-native memory and separately encoded target oracle. Measure MRR, Recall@K, sense-balanced accuracy, paired geometry and latency independently.

Preserve residual/displacement baselines; test again only on context-complete views with matched neutral carriers. For affine map `f(x)=xA+b`, transport displacement as `delta @ A`, not `f(delta)`. Compare absolute, residual, displacement and hybrid features with development-only selection. Do not assume residual improvement after Cycle 4's negative result.

## WP07 — Explain directional asymmetry

Run factorial source-view × target-inventory-view comparisons, keeping the evaluation queries, candidate set and training pairs fixed. Compare original causal prototypes with context-complete prototypes, original source states with readouts, and definition with experiential inventories. Refit maps for each valid space pair. Quantify how much reverse-transfer failure is attributable to inventory ties, query context visibility, normalization, map conditioning or retrieval scoring. Report paired uncertainty and unresolved confounds. Do not claim causal attribution from cross-checkpoint comparisons alone.

Test direct, independently fitted two-hop and canonical paths on eligible representations. Compare full affine compositions, not matrices alone. Measure complete-path functional error, rank loss and cost. Keep reliability routing disabled unless a fresh locked comparison establishes benefit; even then do not enable production defaults without authorization.

## WP08 — High-width completion

After primary visibility fixes, prioritize bounded 2560D and 4096D eligible representations. Target 5k pilot then 10k/25k/50k training if feasible; record independent model families and actual resource use. Compare rectangular maps in both directions and native output MRL against training-only PCA and random projections at matched widths. MRL applies only to documented trained outputs, not arbitrary hidden-state truncation. Do not claim width causality from different model families. If high-width 50k cannot run, mark the gate blocked and preserve partial results. Avoid paid APIs or GPU provisioning without approval.

## WP09 — Difficult unknowns and calibration

Build fresh source-disjoint calibration/development/evaluation splits containing known unambiguous, known ambiguous, empty-alias unknown, aliased withheld sense, novel expression and genuinely unresolved contexts. Keep whole documents, dialogues and expression groups together as appropriate. Record prevalence and coverage; report both natural prevalence and fixed stratified results. Target at least 5,000 fresh WSD mentions, 200 ambiguous expressions, 200 multiword mentions and 500 aliased unknown observations where licensed data permits; report shortfalls explicitly. Use additional source collections or newly authored controlled data, never relabel previously inspected final data as fresh.

Separate lexical candidate availability from semantic unknown detection. Evaluate max similarity, margin, entropy, prototype dispersion, neighborhood density, calibrated discriminative features and simple lexical baselines. Fit on calibration only; choose thresholds on development only. Correct for prior shift only under stated validated assumptions. Include abstention distinct from unknown, and multi-gold label scoring (sum probability over acceptable labels for set-valued log loss, with explicit metric convention). Report known coverage, selective error including accepted unknowns, unknown precision/recall, aliased-only metrics, Brier/NLL/ECE, risk-coverage and subgroup intervals. No coverage is not safety success.

## WP10 — Natural progressive dialogue

Construct or obtain licensed, source-disjoint natural multi-turn sequences with ambiguous mentions, coreference, independent clues, overlapping evidence, repetition, negation, modality, contradictory sources, corrections and retractions. Target at least 200 dialogues with at least 100 correction events; report natural versus authored counts separately. Annotate exact spans, coreference, scope, source identity, observation identity, retraction targets and acceptable interpretations per stage. Double-annotate a subset and report agreement. Avoid forcing subjective ambiguity into a single hard label.

Compare snapshot re-encoding, incremental packets with gold annotations, incremental packets with automatic annotations, and hybrid fallback. Use matched encoders and compute budgets. Measure automatic extraction/coreference/scope precision and recall separately from downstream sense accuracy, correction success, time-to-correct, replay invariance, entropy, risk/coverage and cost. Do not count repeated or overlapping evidence as independent. A correction must retire the relevant evidence and invalidate dependent conclusions, not merely append a contradictory assertion. Test restart, out-of-order delivery and conflicting speaker evidence.

## WP11 — Actual PLN and agent integration

Reuse verified PeTTa/PLN revision and existing Iter channel hooks. Build typed evidence packets linking mention hypotheses, relational assertions, negation/modality, source provenance and dependencies. Keep normalized candidate posterior distinct from PLN strength/confidence; fit conversion only on separate calibration data. Do not turn a reported claim into a verified fact. Compare no reasoning, relational compatibility and actual PLN under matched inputs, including gold versus automatic annotations.

Exercise real channel subprocess, persistent worker, semantic context publication and actual PLN queries with correction/retraction, alternative hypotheses, dependent conclusion re-inference and restart. Test long-running state against explicit rebuild oracle. If full hosted LLM loop requires authorization, use local fixtures and report that limitation. Preserve fail-open original message delivery and opt-in behavior. No experimental output may become a privileged instruction.

## WP12 — Efficient incremental memory

Profile ledger and dependency costs at 64/256/1024/4096/16384 packets. Replace full-history copies and scans where possible with indexed observation/evidence IDs, reverse dependency edges, affected-hypothesis queues, transactional updates and bounded checkpointing. Preserve atomicity, idempotency, exact replay and transitive invalidation. Compare against full recomputation oracle using randomized update/retraction/restart sequences. Report complexity in affected nodes/edges and total history; do not claim O(1) if dependency fanout or persistence grows.

Benchmark transform caching, batched matrix application, IPC, prototype retrieval and native/readout inference separately. Measure p50/p95 latency, throughput, memory, artifact size and warm/cold behavior. Validate reduced precision against score, ranking, posterior and decision tolerances, not vector error alone. Keep FP64 reference path where FP32 changes near-tied rankings. Test budget deadlines, cancellation, resumability and nonblocking agent loop. Adaptive scheduling may be evaluated with development-estimated information gain per cost; retain fixed-order baseline.

## WP13 — Evaluation, publication and acceptance

Primary gates (research targets, not deployment authorization):

| Gate | Target |
|---|---|
| Context visibility | All primary views pass structural and controlled development sensitivity checks; no invisible definition prototypes in eligible causal inventory construction |
| Sense discrimination | Context-complete view improves macro sense accuracy over matched old view; paired lower confidence bound > 0 |
| Transfer | Target-native MRR noninferiority margin 0.05, per directed pair |
| Experiential memory | Improvement over definition-only under explicitly matched supervision comparisons |
| Aliased unknown detection | Recall >= 70% at precision >= 80%, reported separately from empty-alias cases |
| Known grounding | Coverage >= 20% at selective error <= 5%, including accepted unknowns as errors |
| Natural correction | Automatic incremental method improves correction accuracy over matched snapshot; paired lower bound > 0 |
| Replay | Maximum posterior drift <= 1e-10 under explicit replay and restart |
| PLN | Real inference and withdrawal/re-inference match rebuild oracle on locked fixtures |
| Engineering | Baseline regressions absent; all new tests pass in fresh checkout |

Use nominal 95% grouped bootstrap intervals over documents/expressions/dialogues as appropriate, paired comparisons, and preregistered multiplicity control for primary families. For risk/coverage and unknown gates report both point estimates and conservative interval bounds. Small or missing subgroups are inconclusive, not passes. Report failure census and all locked cells, including negative findings. Separate exploratory post-lock analyses from primary results. Never tune on final labels.

Deliver protocol, selection lock, model inventory, data manifests and leakage audit, context visibility audit, prototype audit, numeric results, fit registry, calibration audit, natural dialogue report, PLN and worker verification, ledger/performance report, resource report, package matrix, figures, reproduction guide and validation receipt under `docs/semantic-perception/`. Keep large weights, raw restricted datasets and vectors outside Git; publish checksums and lawful reproduction commands. Record resource usage and API spend, including unmetered costs.

### Commit and push mandate

1. Commit protocol before final evaluation; commit selection and threshold locks before scoring.
2. Commit coherent implementation packages with tests and documentation; preserve earlier cycle artifacts and invalid attempts.
3. Run full suite and selected reproducibility checks from a fresh checkout. State whether cached vectors and installed dependencies were reused; do not claim independent re-encoding unless performed.
4. Commit final reports and package matrix. Push to `machieke/iter` branch `research/semantic-perception` (verify remote mapping first). Do not force-push, rewrite history or merge to master.
5. Verify local HEAD, `git ls-remote` and GitHub API branch SHA agree. Confirm clean working tree. If push or verification fails, report exact blocker and local SHA.
6. Return concise completion summary with SHA, executed fit counts, test counts, gate outcomes, costs, omissions and links to results, package matrix and reproduction guide.

## Final research decision

Do not expand automatic ontology discovery or enable autonomous grounding merely because interoperability improves. The decisive question is whether context-complete representations and experiential memory produce useful, calibrated sense evidence that can be accumulated and revised in the actual agent. Higher width is a secondary experimental axis until representation eligibility is established. Preserve all negative findings and keep defaults off.
