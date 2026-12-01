# Iter Semantic Perception — Cycle 3
## High-dimensional alignment and functional semantic transfer

**Repository:** https://github.com/machieke/iter
**Branch:** `research/semantic-perception`
**Reviewed baseline:** `17e4fae62e6a3a13ea9df4d2bf076e0250c7f9ce`
**Primary reference:** [Plato's Key — Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## 1. Execution mandate

Execute this as a consolidated research cycle, not merely a design exercise. Inspect the current branch and reconcile any changes since the reviewed baseline. Preserve Cycle 1 and Cycle 2 artifacts and negative findings. Do not merge master, rewrite history, deploy services, use paid APIs or publish datasets without authorization. Commit coherent work packages and push the completed cycle to the research branch.

The central question is whether high-dimensional contextual mention representations can be transferred between independently trained models sufficiently well to query a shared symbolic concept memory. Do not assume the answer is positive.

Cycle 2 used 60 training contexts and 8–24 dimensional PCA projections. Its primary 16-dimensional projection retained only 32.6%, 17.9% and 15.2% of held-out centered energy across the three models. Alignment and compression effects are therefore confounded. The reported accuracy of aligned fusion (56.82%) versus native fusion (64.77%) does not settle the full-dimensional hypothesis.

Stanford's factual activation-transfer task is not identical to our contextual embedding retrieval task. Verify the paper's methods and dimensionality findings directly, record exact references, and distinguish reproduction from adaptation. Do not treat its results as evidence that our approach already works.

## 2. Research questions

1. Does full-width orthogonal alignment preserve semantic distinctions better than severe compression?
2. How do training sample size, effective rank, model family, layer and pooling affect transfer?
3. Can an A-encoded query retrieve concepts from a memory built exclusively using B, without B inference on the query?
4. Do independently fitted transitive paths retain functional utility, and can validation-selected paths improve it?
5. Does alignment provide benefits over native retrieval, independent projection and ordinary score fusion?
6. Can aligned queries distinguish ambiguous known senses and abstain on genuinely unknown senses?

## 3. WP01 — Baseline and preregistration

- Record HEAD, environment, dependencies, available RAM/VRAM/disk, CPU/GPU and model revisions.
- Re-run existing tests and reproduce Cycle 2 metrics where feasible. Report discrepancies.
- Freeze a protocol before inspecting new final evaluation labels or metrics. Commit the protocol first.
- Keep prior fixtures as regression/development data, not fresh holdout evidence.
- Preserve opt-in runtime behavior; do not activate experimental transforms by default.

## 4. WP02 — Model selection and representation extraction

Select at least three independently trained model checkpoints with equal native hidden width, preferably 768 or greater. Include at least two distinct model families and document shared training lineage. Evaluate candidates such as BERT-base, RoBERTa-base and DeBERTa-base variants, subject to verified width, licensing, availability and resource constraints. Include a retrieval-trained encoder if compatible; distinguish its token states from its intended sentence embedding output.

Retain the original three checkpoints as historical controls where practical. Do not select models based on final test results. Pin exact revisions and tokenizer versions. Use safe model loading without remote executable code.

Extract contextual token states from complete context windows, then pool the annotated target span. Compare relative layer depths 10%, 25%, 50%, 75%, 100%, mapping to actual layer indices and deduplicating repeated indices. Compare mean, first/head-token where justified, and model-native pooling where applicable. Keep representation identities exact: model, revision, layer, pooling, normalization, preprocessing and width. Do not mix incompatible spaces.

Use gold spans for the primary geometry experiment to isolate extraction errors. Evaluate automatic span extraction separately. Include isolated-word and marked-target controls. Cache token/span representations using content-addressed keys; stream or shard large arrays instead of retaining all layers and models in RAM.

## 5. WP03 — Corpus and leakage controls

Build a diverse paired corpus targeting 50,000 contextual mention observations, with nested training sizes 1k, 5k, 10k, 25k and 50k. A smaller pilot is allowed but cannot substitute for the full experiment without an explicit resource-blocked status. Use licensed public corpora with recorded provenance and reproducible extraction. Distinguish authentic contexts from synthetic fixtures. No paid generation without authorization.

Include concrete and abstract concepts, entities, actions, properties, multiword mentions, ambiguity, negation, modality and cross-sentence context. Align identical source character spans across tokenizers. Count unique contexts, mentions, documents and concepts; multiple spans from one sentence are not independent samples.

Create separate alignment-training, development/model-selection, calibration and frozen final evaluation partitions. Group by document, expression, concept/sense and template where appropriate. Include distinct held-out-expression, held-out-concept and held-out-domain tracks. Deduplicate exact and near-duplicate contexts across splits. Record hashes, licenses, group assignments and inventory availability. Known-inventory definitions may be available at test time but must not enter alignment fitting or calibration for held-out concepts. Include external word-sense benchmarks where licensing and annotation compatibility permit, e.g. SemCor and standard WSD evaluation corpora. Report any overlap with training sources.

Target at least 100 ambiguous expressions with multiple contexts per sense for functional evaluation, plus withheld senses, unknown expressions, ambiguous contexts and progressive correction sequences. Report actual independent group counts. Freeze labels and split manifests before final runs.

## 6. WP04 — Full-dimensional alignment

Use row-vector convention. For paired matrices X and Y, solve min ||XR-Y||_F subject to R^T R=I for equal-width spaces. For centered alignment use training means only. Compute U,S,V^T = SVD(X_c^T Y_c), R=UV^T. Evaluate orthogonal maps (including reflections), proper rotations (determinant +1), centered maps and global positive scaling. Keep complete affine maps for composition. Compare regularized linear maps and identity where meaningful.

The primary configuration MUST use equal-width native representations without PCA. No projection, hidden truncation or zero-padding may be described as a full-dimensional rotation. For unequal widths, evaluate rectangular semi-orthogonal maps separately and state which side preserves norms and where information is lost.

Report singular spectrum, numerical rank, effective rank, condition diagnostics and residuals. For centered X, rank <= min(n-1,d); the paired cross-covariance can be lower rank still. A rank-deficient fit leaves directions unconstrained. Do not claim a uniquely identified full-space mapping merely because SVD returns a square orthogonal matrix. Compare training sizes and stability across independent grouped subsamples.

Compute covariance in batches with stable precision. Verify orthogonality, determinant where required, finite values, shape, affine composition and serialization. Store immutable transformation IDs and training provenance. Fit all preprocessing exclusively on training data.

## 7. WP05 — Dimensionality and sample-size scaling

Evaluate dimensions 16, 32, 64, 128, 256, 512, and native width (e.g. 768); include 1024+ when supported by a selected model. Skip infeasible dimensions explicitly. For reduced dimensions fit PCA independently on each model's training representations. Measure held-out centered energy, neighborhood preservation and semantic classification before alignment. Include independent PCA retrieval without rotation.

Cross dimensionality with nested training sizes. Use the same held-out observations for paired comparisons. Report learning curves, transfer curves, confidence intervals, rank, time, peak memory and artifact sizes. Separate training-energy retention from held-out retention and neither from actual semantic utility.

To control cost, use a staged design: pilot layer/pooling selection on development data; then dimension/sample-size sweep on frozen selected representations; finally locked evaluation. Predeclare the selection rule and compute budget. Do not choose the best configuration using final labels. Use at least three fixed grouped sampling seeds where feasible and report every attempted configuration.

## 8. WP06 — Functional semantic transfer (primary endpoint)

Construct a concept inventory in target model B's native space using definitions and/or contextual prototypes independent of query examples. Encode each held-out query only with model A. Transform A→B and retrieve against the B inventory. Do not invoke B on that query in the transfer execution path. Compute B's direct query embedding separately as an oracle/reference baseline, not a transfer feature.

Evaluate every directed model pair. Test lexical-gated disambiguation and ungated retrieval separately; the latter must not use the correct alias to restrict candidates. Preserve unknown candidates. Report known-sense accuracy, macro F1, Recall@K, MRR, wrong-sense retrieval, unknown precision/recall, AUROC/AUPRC where appropriate, NLL, Brier, ECE and risk/coverage. Use paired expression/document-level bootstrap intervals. Report absolute metrics and paired differences; relative retention ratios are secondary and undefined when denominator is zero.

Required controls:
- lexical prior; A native memory/query; B native memory/query;
- independent native score fusion (requires multiple query encoders);
- independent PCA retrieval/fusion;
- aligned single-source transfer and aligned fusion (separate results);
- identity, random orthogonal and shuffled-pair learned transforms;
- ridge/general linear maps as non-rotation controls.

Match prototype inventory, candidate policy and calibration data across applicable controls. Report inference costs separately: single-source transfer must not be conflated with multi-model fusion. Compare transfer against both target-native utility and the best resource-matched baseline. Geometry metrics (cosine, reconstruction, exact-pair retrieval, neighborhood overlap, hubness) are secondary, not proof of semantic correctness.

## 9. WP07 — Layer and pooling selection

On development data compare functional transfer across source/target layer pairs and pooling strategies. Include geometric-similarity-based selection as a control. Select configurations by a preregistered functional metric, with calibration and compute as secondary criteria. Lock selections before final evaluation. Report whether geometry-based and functional rankings agree. Do not describe contextual pooled-state transfer as Jacobian alignment or activation injection into a generative model.

## 10. WP08 — Transitivity and reliability graph

Fit A→B, B→C and A→C independently using paired training data. Compare direct and composed affine maps on identical held-out queries. Evaluate all directed triangles and return cycles. Report matrix/offset errors, output errors, functional retrieval, sense preservation and uncertainty. A cycle that closes algebraically is not proof of semantic transfer.

Prototype a directed transformation graph with edges labeled by source/target space IDs, validation domain, measured transfer reliability, uncertainty, cost and transform ID. Compare direct path, fixed two-hop path and development-selected reliability path. Limit paths to simple paths with a fixed maximum hop count; do not multiply edge accuracies as if independent. Validate complete paths on development data, lock selection and evaluate on final data. Compare pairwise fitting with a jointly aligned canonical reference space; report the latter's built-in cycle consistency separately. Keep graph routing experimental unless it beats direct routing on held-out utility.

## 11. WP09 — Working-memory integration and open-set diagnostics

Integrate selected transforms behind existing backend-neutral contracts and explicit configuration. Preserve original vectors, evidence provenance, replay invariance, atomic evidence replacement and retrospective revision. A transformed copy is not independent evidence. Verify calibration is specific to model/layer/pooling/transform/candidate policy.

Evaluate progressive sequences with ambiguity, independent clues, replay, contradiction, correction and negation. Compare full-context snapshot replacement with incremental evidence accumulation as a bounded secondary experiment: identify observation IDs, dependencies and retractions; avoid counting overlapping context or multiple encoders as independent. Include explicit relation/coreference annotations to isolate semantic inference from parser failures. Measure correction accuracy, unknown recall, false grounding, probability drift, encoder passes and latency. Do not claim PLN inference unless actual PeTTa/PLN runtime is exercised. Keep ontology promotion and automatic concept discovery deferred.

## 12. WP10 — Reproducibility, gates and publication

Engineering gates (mandatory):
- existing tests pass or regressions are explicitly resolved; new math, provenance, leakage, registry, single-source execution, replay and path tests pass;
- reproducible corpus manifests, exact model revisions, configuration, seeds and command lines;
- full-width experiments with adequate rank diagnostics, or explicit blocked status;
- all controls and frozen held-out metrics reported, including negative results;
- no silent runtime default changes, no unapproved network/paid services or deployment;
- independent fresh-checkout verification where resources permit.

Research decision gates (not mandatory positive outcomes):
- Full-width benefit: paired held-out improvement over 16D with uncertainty reported; isolate projection versus rotation effects.
- Functional interoperability: report target-native utility retained and improvement over random/shuffled controls. Set any operational noninferiority margin on development data before final evaluation; no retrospective threshold selection.
- Rotation-specific benefit: compare against independent PCA and native score fusion with matched resources. Claim superiority only when paired evidence supports it.
- Transitivity: report direct versus composed utility and uncertainty; enable reliability routing only if validated.
- Grounding: report unknown-sense recall and false-grounding risk; do not enable confident autonomous grounding on weak calibration.

A negative result is a valid research outcome. If compute, data licensing, model access or runtime availability blocks a package, document exactly what ran, what did not, and why. Do not substitute tiny synthetic experiments and mark full validation complete. Do not silently reduce the native-width primary experiment to a low-dimensional one.

## 13. Deliverables

Use existing repository conventions. Suggested paths:

- `docs/semantic-perception/cycle-3-protocol.md`
- `docs/semantic-perception/cycle-3-results.md`
- `docs/semantic-perception/cycle-3-report.json`
- `docs/semantic-perception/cycle-3-package-matrix.md`
- `docs/semantic-perception/cycle-3-reproduction.md`
- `experiments/semantic/` for corpus, scaling, transfer and graph tools
- `tests/` for regression and new invariants

Include dimensionality and sample-size curves, layer/pooling heatmaps, directed transfer matrix, direct/transitive comparison, calibration/open-set results, compute measurements and a failure census. Record dataset and model licenses. Keep large vectors, weights and generated caches out of Git; commit reproducible manifests and hashes instead. Update specification coverage and usage docs without rewriting prior results.

## 14. Commit and push instructions

1. Confirm current branch and working-tree status; preserve unrelated user changes.
2. Commit preregistration before final evaluation.
3. Commit each coherent work package with descriptive messages and relevant tests.
4. Run final regression and research checks; record exact commands and outcomes.
5. Commit reports and package matrix, explicitly marking completed, partial, blocked and unmet research hypotheses.
6. Push to `origin research/semantic-perception` without force. If remote has advanced, inspect and reconcile safely; never overwrite another contributor's work.
7. Verify local HEAD equals the remote branch SHA after push. Report commit SHA, links, test counts, metrics, blockers and working-tree status. Do not claim publication until verified.

## 15. Final report question

Answer explicitly: does increasing dimensionality and training coverage enable useful model-independent concept grounding, or does the evidence still favor native semantic memory and score fusion? Distinguish what is demonstrated, what remains inconclusive, and what should be tested next.
