# Iter / Omega semantic perception — Cycle 6

## 1. Execution mandate

Repository: `machieke/iter`; branch: `research/semantic-perception`.
Frozen baseline: `28fe0ddfb2cce6b263ccdfc20a3811ecd14719dd`.
Implement, measure, document, commit and push this research cycle. Preserve previous reports and disabled experimental defaults. Inspect the existing contracts before changing them. Do not equate implementation completion with research success.

## 2. Motivation and hypotheses

Cycle 5 reported 173 passing tests, 74/90 primary maps, Qwen macro sense accuracy improving from 0.1952 to 0.3382, only BGE→Mixedbread passing transfer noninferiority, zero known commitment coverage, and automatic correction of 58/112 natural state changes, identical to snapshot reconstruction. Gold correction achieved 112/112. These are frozen reference results, not new independent verification.

Primary hypothesis: candidate-conditioned context compatibility improves sense discrimination and calibrated selective grounding over embedding retrieval alone. Secondary hypotheses: separate retrieval and discrimination views preserve interoperability; structured semantic observations improve incremental correction; PLN adds measurable utility given matched evidence. None is assumed true.

## WP01 — Baseline and preregistration

- Reproduce baseline tests and selected cached fits; distinguish cached reproduction from fresh encoding.
- Read Cycle 5 protocol, results, package matrix and existing perception/PLN/worker code.
- Commit a protocol before final evaluation: datasets, model revisions, splits, primary endpoints, controls, thresholds, multiplicity, resource tiers and stop rules.
- Freeze all previous evaluation sets as regression/development data. Seal fresh final labels from selection and fitting. Record every attempted cell and omission.

## WP02 — Fresh evidence benchmark

Construct a source-disjoint benchmark using lawful public WSD, WiC and dialogue sources, supplemented by independently reviewed controlled minimal pairs. Aim for 5,000 final mentions, 200 ambiguous expressions, 200 multiword mentions, 500 aliased withheld-sense examples, 200 genuinely unresolved contexts and 500 natural correction events. Report actual counts; do not silently substitute easier cases. Group by document, expression and dialogue; audit normalized duplicates, source-prefixed IDs, exact label coverage, inventory exposure and incidental lexical overlap before scoring. Preserve multi-gold labels. Separate train, development, calibration and final data. Record pretraining exposure as unknown.

Include matched same-token opposite-sense pairs, suffix/prefix evidence, negation, modality, quotation, conflicting clues, distractors, corrections, source attribution and novel senses of known aliases. Distinguish ambiguity among known senses, missing inventory senses and missing aliases. Annotate evidence spans, referents, relation polarity, scope and retraction targets; obtain independent human agreement where feasible, otherwise report missing validation. Keep natural dialogue and authored diagnostics separate. Never use gold spans or lemmas in an arm labeled end-to-end automatic.

## WP03 — Candidate-conditioned semantic scorer

Add a backend-neutral `CandidateEvidenceScorer` interface with capability metadata and batched scoring of `(context, occurrence, candidate)` triples. Candidate includes stable concept ID, definition and optional provenance-tagged examples. Mark exact target offsets; include full relevant context. Treat text as data, not instructions. Return raw compatibility, contradiction/neutral support where available, model revision, input hash, truncation status and cost. No score is inherently a posterior or proof of truth.

Evaluate local cross-encoder rerankers, NLI-style entailment models and target-conditioned bi-encoders. Select pinned checkpoints and templates on development only. Include a lexical/frequency prior, native cosine, matched-label linear/ridge classifier, independent score fusion and a simple candidate-relative margin baseline. Compare zero-shot and supervised tracks separately with identical label budgets. Optional generative judge is a separately costed, authorized comparison, never mandatory. Check candidate order, paraphrase, definition length, lexical overlap, distractor, negation and context-switch sensitivity. Include shuffled-context and swapped-definition controls. Report oracle candidate-set and retrieved candidate-set performance; retrieval failures count in end-to-end metrics.

Example: context `The Jaguar was taken to a mechanic because its engine overheated.`; target `Jaguar`; candidates `vehicle`, `animal`, `unknown`. Score candidate compatibility with the actual occurrence, not whether the sentence asserts a verified world fact. Unknown is a calibrated rejection option, not merely a third arbitrary text prompt.

## WP04 — Dual-view semantic architecture

Maintain separate retrieval/interoperability and discrimination views under exact versioned space identities. Preserve native vectors, target-conditioned readouts and provenance. Use cheap retrieval to shortlist candidates; invoke expensive candidate scoring only when useful. Test fixed candidate budgets K=2/5/10/20 and oracle retrieval. Compare native retrieval, transferred retrieval, native retrieval plus reranking, transferred retrieval plus reranking and exhaustive scoring. Measure candidate recall, final accuracy, latency and encoder calls. No target query encoder in source-only transfer arms; separately disclose any target-side reranker.

## WP05 — Selective rotation research

Reuse Cycle 5 eligible 1024D views and frozen 768D controls. Prioritize BGE↔Mixedbread and Qwen asymmetry. Compare orthogonal, ridge, identity, shuffled and random controls; full affine composition for absolute vectors, linear part only for displacement. Evaluate independent source/target views, target-native memory and matched encoder-count score fusion. Use 5k/10k pilots and 50k fits only where justified by locked development results and resources. Keep 2560/4096D and MRL/API studies separate optional tiers; no compressed substitute for missing native-width runs. Test context visibility before alignment. Record rank, conditioning, normalization, hubness and numerical precision. Do not enable routing without fresh functional gain. Distinguish retrieval interoperability from discrimination and grounding.

## WP06 — Automatic semantic observations

Implement replaceable extraction adapters for spans, entity linking, coreference, semantic roles, negation/modality/scope and explicit corrections. Compare existing conservative parser, stronger local parsing/coreference models and optional authorized structured LLM extraction. Retain offsets, source identity, confidence and unresolved alternatives. Measure component precision/recall/F1 on annotated subsets and end-to-end performance separately. No hard-coded Jaguar or dataset-specific answer rules. Gold annotations are an oracle only. Preserve original channel delivery on failure.

## WP07 — Incremental evidence ledger

Use existing indexed ledger and immutable evidence IDs. Define packets containing observation IDs, target mention/referent hypotheses, candidate likelihood ratios, dependencies, correlation groups, source, timestamp, model/calibration IDs and retraction links. Distinguish new independent observations from overlapping context snapshots. Candidate-conditioned posterior scores must be converted to evidence relative to their fitted prior before combining; avoid multiplying correlated scores. Use conservative grouping or learned conditional updates validated on held-out sequences. Support candidate-set changes, atomic replacement, replay idempotence, withdrawal, restart and transitive invalidation. Retain ambiguity and unknown mass. Compare full-prefix snapshot, incremental packets and hybrid fallback under matched evidence/model budgets. Report correction latency, censored failures, posterior trajectories and costs.

## WP08 — Calibration and open-set grounding

Fit probability calibration only on calibration data; select acceptance thresholds on development, never final. Evaluate temperature/log-linear calibration, candidate margins, absolute compatibility, contradiction, prototype dispersion and calibrated reject options. Include representative aliased unknowns in calibration and report prevalence shift. Separate missing-alias detection from semantic unknown detection. Report multi-gold NLL, Brier, ECE, AUROC/AUPRC, risk-coverage and per-subgroup metrics. Unknown precision/recall must be measured on aliased unknowns separately. Abstention is valid but zero coverage is not success. Count accepted unknowns as false grounding. Use grouped intervals and conservative binomial references for rare errors. Preserve probability versus evidence confidence versus PLN truth-value distinctions.

## WP09 — Actual PLN quality experiment

Use the existing PeTTa/PLN.Query integration with pinned runtime. Compare (A) no relational reasoning, (B) simple relational compatibility, (C) actual PLN inference using identical candidate inventories and observation inputs. Cross each with automatic and gold annotation arms. Measure natural-data sense accuracy, correction, contradiction, unknown detection, selective risk and compute cost. Prevent gold relations leaking into automatic arms. Calibrate truth-value conversion separately; never equate `(stv strength confidence)` with normalized posterior. Track support dependencies and verify retained-state withdrawal/re-inference against full recomputation, including cycles, conflicting sources and repeated evidence. If natural quality comparisons cannot run, report blocked rather than claiming mechanics demonstrate quality.

## WP10 — Anytime agent policy

Implement opt-in staged execution: cheap extraction/retrieval → candidate scoring → additional evidence or PLN → abstain/ground provisionally. Schedule using development-estimated expected information gain or risk reduction per unit cost, with urgency and action consequence constraints. Compare fixed-order and adaptive policies at matched time/operation budgets. Support deadlines, cancellation, resume, replay and checkpoint recovery. Never force commitment on budget exhaustion. Keep downstream interpretations untrusted and revisable; no autonomous ontology promotion or external actions. Exercise actual channel, worker, storage and PLN bridge; distinguish hosted agent loop if not run.

## WP11 — Performance and numerical integrity

Benchmark warm/cold encoder, candidate batching, transformation, retrieval, calibration, ledger, IPC, journal/checkpoint and restart costs separately. Test 64/1024/16384 packets and varying active dependency fanout. Compare indexed updates with full recomputation oracle; avoid O(1) claims where persistence or fanout grows. Use FP64 reference for transformations and compare FP32 decisions, posterior error and near-tie sensitivity. Establish explicit compute/RSS/disk/time limits before execution, continuous or bounded-gap monitoring with fail-closed behavior, and measured forecasts for expensive tiers. Record local unmetered costs and API spend. No paid calls, private data transmission or service deployment without authorization.

## WP12 — Locked research gates

Proposed gates to preregister before final scoring:

| Gate | Target |
|---|---|
| Candidate-conditioned discrimination | Paired macro sense accuracy gain ≥5 percentage points over best matched baseline, adjusted lower CI >0 |
| Retrieval shortlist | Recall@K ≥95% for known acceptable senses at a declared K |
| Transfer | MRR difference lower bound ≥−0.05 versus target-native; report each direction |
| Aliased unknown | Recall ≥70%, precision ≥80% |
| Known grounding | Coverage ≥20%, selective error ≤5%, including accepted unknowns |
| Natural correction | ≥10 percentage point gain over matched snapshot, adjusted lower CI >0 |
| PLN utility | Positive paired gain over matched no-reasoning and relational controls, with costs reported |
| Replay | Maximum posterior drift ≤1e−10 |
| Retraction | Retained-state outputs agree with full recomputation at declared tolerance |
| Engineering | Baseline regressions and new tests pass; original channel delivery preserved |

Use document/expression/dialogue clustered paired bootstrap (at least 2,000 replicates), preregister multiplicity families and report point estimates plus intervals. For unknown and grounding gates require conservative interval bounds, not only point estimates. Report insufficient sample coverage as inconclusive. Do not change gates after seeing final labels. Negative outcomes are valid. These are research gates, not deployment approval.

## WP13 — Deliverables and publication

Produce `docs/semantic-perception/cycle-6-protocol.md`, `cycle-6-results.md`, `cycle-6-package-matrix.md`, `cycle-6-reproduction.md`, machine-readable metrics, model/data manifests, selection and calibration locks, leakage audit, failure census, planned-cell registry, resource report and validation receipt. Include commands, hashes, seeds, environment, exact denominators and missing cells. Preserve failed attempts and repair history; any label integrity failure invalidates affected scores and requires documented locked rerun. No raw licensed datasets, credentials, private text, model weights or large caches in Git.

Commit protocol before evaluation, then implementation, locks, results and validation in logical commits. Run full tests and verify selected fits and inference from a fresh checkout; distinguish reused caches/dependencies from independent reproduction. Check `git diff --check`, clean working tree and branch identity. Push to the configured remote for `machieke/iter` on `research/semantic-perception` without force or history rewrite. Verify local HEAD, remote Git ref and GitHub API SHA agree. If push or verification fails, report exact blocker and do not claim publication.

Final report must state what ran, what passed, what failed, what was blocked, costs, test count, commit SHA and links to results/package matrix/reproduction. Keep all experimental defaults off. Do not expand ontology discovery until useful calibrated grounding and aliased-unknown recognition are demonstrated.
