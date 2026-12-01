# Iter / Omega Semantic Perception — Cycle 4
## High-dimensional interoperability, contextual displacement and incremental grounding

**Target:** `machieke/iter`, branch `research/semantic-perception`  
**Frozen baseline:** `22ad7e194683483b33b6f5c9d53d533df4f4ac30`  
**Mandate:** Execute a consolidated research cycle, not merely a design exercise. Commit and push completed work, preserve negative findings, and verify the remote SHA. Do not enable experimental capabilities by default.

## 1. Motivation and frozen findings

Cycle 3 completed 630 alignment fits and reported 83 passing tests. At 768 dimensions, directed transfer MRR was 0.367–0.408 versus 0.075–0.204 at 16D, retaining 90.5–98.1% of target-native MRR. Native three-model score fusion reached 0.443. Known-sense top-1 transfer accuracy was only 18.5–22%; known commitment coverage at confidence 0.8 was zero. Ridge sometimes beat rotation. Incremental correction with gold coreference and retractions reached 68.8–93.8%, but automatic inference was not demonstrated. Preserve these distinctions and the original reports.

The central question is whether high-dimensional, retrieval-trained representations and context-induced changes enable practical model-independent concept memory. Do not equate vector matching, lexical matching, or cycle consistency with semantic grounding. Stanford's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) motivates this work but its activation-transfer task is not identical to ours.

## 2. WP01 — Baseline, protocol and resource plan

- Inspect current branch, runtime contracts, Cycle 3 reports, corpus manifests and test suite. Reproduce the frozen baseline from an isolated checkout; report tolerances and missing assets.
- Record CPU/GPU, RAM/VRAM, disk, model availability, licenses, estimated token counts, runtime and API cost. Use local inference first. No paid API calls, external data transmission, deployment, or credential changes without explicit authorization. Never commit secrets, raw restricted corpora, model weights or large vector caches.
- Commit a preregistered protocol before final scoring: model revisions, splits, representation contracts, primary comparisons, selection procedure, metrics, gates and compute tiers. Lock selection before opening final labels. Amendments must be dated and exploratory where appropriate.
- Preserve prior artifacts and default runtime behavior. Do not rewrite history or merge master without authorization.

## 3. WP02 — Model inventory and local encoder integration

Verify actual checkpoint names, output widths, hidden widths, pooling, instructions, licenses, MRL support, revisions and safe loading against current provider documentation/model cards. The following are candidate targets, not verified availability guarantees.

| Candidate | Proposed maximum output width | Track |
|---|---:|---|
| Qwen3-Embedding-0.6B | 1024 | Local mandatory target |
| BGE-M3 | 1024 | Local mandatory target |
| mxbai-embed-large-v1 | 1024 | Local mandatory target |
| multilingual-e5-large | 1024 | Local additional |
| Qwen3-Embedding-4B | 2560 | Local high-width target |
| Qwen3-Embedding-8B | 4096 | Local high-width target |
| Jina Embeddings v4 | 2048 | Local additional |
| voyage-4-nano | 2048 | Local compatibility control, verify |
| OpenAI text-embedding-3-small | 1536 | Optional authorized API |
| OpenAI text-embedding-3-large | 3072 | Optional authorized API |
| Gemini Embedding 2 | 3072 | Optional authorized API |
| Cohere Embed 5 | 2048 | Optional authorized API; verify exact variant |
| Voyage 4 | 2048 | Optional authorized API |
| Voyage Context 4 | 2048 | Optional authorized contextual-chunk API |

Retain BERT/RoBERTa/MPNet 768D controls. At minimum attempt three independent 1024D checkpoints and at least one native model above 2048D, preferably Qwen 4B and 8B. Do not silently substitute 768D or compressed output for high-width experiments. If blocked, record exact resource requirement, attempted mitigation and missing gate. Quantized runs must be labeled separately with numerical parity checks. Qwen variants are related, not independent families.

Implement backend-neutral adapters with exact space identity: checkpoint, revision, layer, hidden/output dimension, pooling, projection, normalization, prompt/instruction, tokenizer, precision and representation type. Preserve original vectors. No implicit downloads or remote fallback. Do not execute unreviewed remote model code.

## 4. WP03 — Optional commercial APIs and compatibility controls

Implement capability-aware, mocked and offline-testable adapters for the listed providers. Use explicit credentials via environment, bounded batching, retries, quotas, cache keys, timeout and cancellation. Verify actual model/version and output dimension; do not assume API aliases are immutable. Log only non-sensitive metadata. Provide cost estimates and dry runs; execute live calls only with authorization and approved public corpus. If not authorized, mark empirical API track NOT RUN, not passed.

Evaluate marked-target inputs separately from whole-message outputs. For contextual-chunk APIs, verify exact chunk boundaries and contextualization semantics. Test deliberately compatible Voyage spaces as a positive control (identity versus learned map) only if documentation and access support it. Do not infer independence from different product names.

## 5. WP04 — Representation contracts and contextual encoding

Separate these tracks: (A) native contextual token pooling / true late chunking; (B) model-intended final embedding with correct query/document instructions; (C) marked-target final embedding; (D) provider-native contextual chunk embeddings. Never call B/C true late chunking. Decoder-only causal token states cannot see later tokens: test suffix evidence, target repositioning and marked-target-at-end separately; do not claim bidirectional contextualization. Verify padding, EOS/last-token pooling, offsets, truncation and multiword spans.

Compare layers at relative depths 10/25/50/75/100%, mean/head/first/last-token pooling where appropriate, intended output, and context windows. Select on development functional sense metrics at both 5k and a larger training size (at least 25k where feasible), not geometry alone. Cache token states or selected span vectors efficiently; avoid storing all layers unnecessarily. Compare matched position, target length, case and instruction controls.

## 6. WP05 — Corpus and leakage controls

Reuse frozen Cycle 3 splits only for regression; previously inspected final labels are development data for new choices. Construct a fresh source/document-disjoint WSD evaluation using licensed public resources (e.g. SemCor training, standard all-words WSD test collections, WiC-style pairs with license checks). Deduplicate exact and near duplicates; audit incidental lexical exposure, inflections, aliases and template overlap. Pretraining exposure is unknown. Maintain distinct training, development, calibration and sealed final splits; group by expression, document, sequence and template as appropriate.

Target at least 50k paired alignment mentions, with nested 1k/5k/10k/25k/50k samples; 100k optional if high-width rank/scaling warrants it. Target 5k fresh final mentions, 200 ambiguous expressions, 500 sense-balanced minimal pairs, 200 multiword mentions, and 500 withheld-sense/unknown-expression cases where feasible. Report achieved counts and gaps rather than fabricating data. Include natural contexts, same-token different-sense pairs, same-sense paraphrases, unrelated distractors, negation, modality, source attribution and corrections. Keep authored diagnostic fixtures distinct from natural data. Inventory definitions and prototypes must be constructed without final query text or labels; separate definition-only from training-example prototype tracks. Include supervised lexical frequency prior, alias gating and ungated retrieval; match supervision when comparing methods.

## 7. WP06 — Full-width and unequal-width alignment

Use row-vector convention. Fit centered and uncentered orthogonal Procrustes, optional positive global scale, proper rotation, ridge, identity where compatible, shuffled pairs and random orthogonal controls. For centered maps, `T(x) = s (x - mu_x) R + mu_y`. Use float64 covariance accumulation and numerically stable SVD; benchmark float32 inference. Record singular spectrum, numerical/effective rank, conditioning, residuals, determinant, orthogonality and seed stability. High dimension does not imply full rank or unique maps.

Primary 1024D track: all six directed pairs among three independent local checkpoints, full native width without PCA. High-width track: native-width maps between available models, including Qwen 2560/4096 where feasible; include independent-family comparisons, not only related Qwen variants. For unequal widths use rectangular semi-orthogonal maps with the correct constraint: for source d <= target k, R R^T = I_d; for d >= k, R^T R = I_k. Compare ridge and shared-space projections. Report both directions; up-mapping cannot recover missing source information. Never label rectangular maps invertible rotations.

Functional endpoint: source-only query into target-native concept inventory, with zero target query inference. Compare target-native oracle, source-native, native fusion and aligned fusion at matched encoder counts. Report target-native MRR retention and absolute sense accuracy. Separate exact-pair retrieval from concept retrieval and same-token discrimination.

## 8. WP07 — Dimensionality and Matryoshka scaling

Test 16/64/128/256/512/768/1024/1536/2048/2560/3072/4096 where valid. Use full native width as reference; compare training-only PCA, provider-supported MRL truncation/output settings, and random projection at matched dimensions. Do not truncate arbitrary models and call it MRL. Distinguish MRL output dimension from hidden-state width. Keep native scoring and centered scoring controls, including projected queries lifted into unchanged native inventory. Fit preprocessing only on training data. Report held-out energy, rank, retrieval, sense metrics and cost.

Avoid an uncontrolled Cartesian explosion: run primary full-width fits and nested size sweeps first, then dimension sweeps on preregistered representative pairs and three grouped seeds. Reuse covariance and vector caches. Report every planned cell as completed, blocked or deferred; no silent omissions or post-hoc winner selection.

## 9. WP08 — Lexical residual and contextual displacement alignment

For model m, mention w, context c and reference c0, define:

```text
absolute:    e_m(w,c)
residual:    r_m(w,c) = e_m(w,c) - e_m(w,c0)
displacement: delta_m(w,t) = e_m(w,c_t) - e_m(w,c_{t-1})
```

Compare isolated lexical reference, neutral matched-position carrier, and training-only per-lexeme centroid. Do not use final labels or final corpus statistics to construct references. Neutral contexts are controls, not guaranteed sense-free. Compare raw versus normalized-before-subtraction and normalized-after-subtraction; record exact contracts. Handle near-zero deltas explicitly.

Evaluate absolute maps applied to residuals, independently fitted residual maps, independently fitted displacement maps, and hybrid absolute/residual scores with development-selected weights. For affine T, differences use only the linear part: `T(x2)-T(x1)=s*(x2-x1)R`; do not add target offset to a delta. Fit paired changes on identical evidence transitions across models. Compare reconstruction, directional cosine, same-sense/different-sense margins, lexical identity probes and functional target-memory retrieval. Construct compatible target residual prototypes from independent definitions/training contexts. Test whether removing lexical signal also removes useful semantics. Include no-context, shuffled-context, shuffled-delta and random-map controls. No assumption that residuals are sufficient statistics or independent evidence.

## 10. WP09 — Transitivity and transformation registry

Evaluate direct versus independently learned two-hop paths and return cycles for absolute, residual and displacement spaces. Compose complete affine maps for absolute vectors and linear parts for deltas. Do not mix representation contracts. Compare canonical joint alignment against independent pairwise fits; built-in cycle consistency is not evidence. Use development-only path reliability estimates with uncertainty, domain, cost and version. Keep routing disabled unless held-out functional utility improves with noninferior risk and measured cost. Include rank loss on unequal-width paths.

## 11. WP10 — Contextual sense discrimination

Primary endpoint: macro sense-balanced top-1 accuracy within the same ambiguous expression; secondary endpoints ungated MRR, Recall@K, pairwise sense margins and contextual improvement over isolated lexical inputs. Evaluate lexical prior, native absolute, native residual, transferred absolute/residual, hybrid and matched-count score fusion. Add matched-supervision linear/contrastive WSD probe as a diagnostic upper reference, not an unsupervised baseline. Evaluate separately by POS, rare senses, multiword spans, source and unseen expression. Report failures where lexical matching dominates contextual meaning. Compare layer selection at larger alignment sample sizes. Do not tune against final scores.

## 12. WP11 — Incremental probabilistic evidence and anytime execution

Preserve atomic snapshot replacement as baseline. Add explicit evidence packets with stable observation IDs, source, mention/coreference hypotheses, polarity, modality, scope, timestamp, dependency/correlation group, likelihood calibration ID, transformation path and retraction links. Distinguish semantic compatibility, posterior probability and source reliability. Calibrate likelihood ratios on separate data; cosine and delta magnitude are not probabilities. Avoid double counting overlapping contexts, replayed observations, or aligned/native views of the same input. Conditional independence must be tested or conservatively modeled.

Compare full-context re-encoding, disjoint clue accumulation, displacement features, hybrid memory and gold-annotation oracle. Separate gold coreference/retraction from automatically inferred versions. Evaluate ambiguous prefixes, corroboration, conflicts, explicit correction, negation, unknown senses and long histories. Test replay invariance, idempotency, confidence-only invalidation, atomic retraction, transitive dependency invalidation, restart persistence and candidate-set changes. Implement automatic coreference/qualifier extraction as an optional evaluated adapter; no hard-coded Jaguar rules. Revisit only affected hypotheses where possible; measure re-encoding counts, memory growth and accuracy versus compute. Preserve unresolved alternatives. Integrate with existing persistent worker and budgets; verify source-only runtime with target query pass count zero. No automatic concept promotion.

## 13. WP12 — Open-set calibration and grounding gates

Distinguish ambiguous known alternatives from withheld senses and entirely unknown expressions. Evaluate absolute score, margin, prototype dispersion, residual compatibility, density and calibrated open-set classifiers; include simple threshold and prior baselines. Use grouped calibration and development-selected thresholds, never final labels. Report unknown precision/recall, AUROC/AUPRC, NLL, Brier, ECE, risk-coverage, known commitment coverage and false grounding. Report fixed 0.8 confidence threshold for continuity. Zero coverage is not safety success. Use document/expression clustered bootstrap intervals and paired comparisons; account for multiple primary tests or label exploratory comparisons.

Proposed research gates (lock before final evaluation): high-width improvement over matched 768D and compressed controls; transfer noninferiority within 0.05 MRR of target-native reference; residual improvement over absolute on sense-balanced accuracy with paired interval above zero; incremental correction gain over snapshot baseline with replay drift <= 1e-10; unknown recall >= 70% at precision >= 80%; known commitment coverage >= 20% at selective error <= 5%, with uncertainty intervals reported. These are research targets, not deployment approval. Negative results are valid. No threshold relaxation after final scoring. No autonomous grounding or ontology expansion unless separately authorized and validated.

## 14. WP13 — Actual PLN and agent integration

Inspect existing PeTTa/PLN runtime and truth-value conventions. If available, implement and execute actual inference for relational compatibility, coreference alternatives and retraction/re-inference. Keep normalized candidate posterior distinct from PLN strength/confidence; use explicit calibrated conversion and provenance. Test real agent channel ingestion, worker lifecycle, cancellation, bounded context, restart, and downstream interpretation. If runtime absent, document exact dependency and reproducible setup; mocked bridge tests do not count as actual PLN validation. Do not install/deploy external services without authorization. Keep feature opt-in and preserve original channel delivery on failure.

## 15. WP14 — Performance, reproducibility and publication

Benchmark cold/warm model loading, encoder passes, batch throughput, p50/p95 latency, matrix application, retrieval, IPC/serialization, peak RAM/VRAM and disk. Compare end-to-end single-source transfer with native target and ensemble; do not infer speedup from matrix FLOPs alone. FP32 square map storage: 1024D 4 MiB, 2048D 16 MiB, 3072D 36 MiB, 4096D 64 MiB. A 4096D map costs ~16.8M multiply-accumulates per vector. Budget for covariance/SVD and multiple cached matrices. Stream shards and avoid redundant copies.

Deliver under existing `docs/semantic-perception/` and experiment conventions:

- Cycle 4 protocol, model inventory/capability manifest, corpus and leakage audit, selection lock, resource/cost report.
- Machine-readable complete results, dimension/sample curves, native/transfer matrices, residual/displacement ablations, sense-balanced and open-set results, risk-coverage, incremental diagnostics and failure census.
- Work-package matrix with evidence and gate status, exact reproduction guide, environment/revision hashes, test report and runtime verification.
- Explicit limitations: API authorization, resource blocks, data coverage, causal context, rank, pretraining exposure, calibration, PLN and generalization.

Run all previous tests plus new contract, math, leakage, replay, calibration, runtime and adapter tests. Verify from a fresh checkout, reproduce manifests and selected primary fits within declared tolerances. Preserve all earlier reports. Do not report unexecuted tests as passing.

### Commit and push mandate

Commit protocol before evaluation; commit selection lock before final scoring; commit coherent implementation and experiment packages as completed. Use descriptive commit messages. Push to the authorized fork branch `research/semantic-perception` (inspect configured remote; do not assume its name). Verify local HEAD equals remote branch SHA using Git and, if available, GitHub API. Confirm clean working tree and fresh-checkout tests. Do not force-push, merge, or rewrite history. If push fails, report exact blocker and local SHA. Final handoff must include commit SHA, links to results/package matrix/reproduction, actual model widths and fits, tests, gate outcomes, costs and omissions. No unnecessary interim handoffs; execute the consolidated cycle within available resources.

## 16. Reference material to verify

- Cycle 3: https://github.com/machieke/iter/blob/22ad7e194683483b33b6f5c9d53d533df4f4ac30/docs/semantic-perception/cycle-3-results.md
- Stanford: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Late Chunking: https://arxiv.org/abs/2409.04701
- Qwen3 Embedding model cards: https://huggingface.co/Qwen
- BGE-M3: https://huggingface.co/BAAI/bge-m3
- Mixedbread: https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1
- Verify current official OpenAI, Google, Cohere, Voyage and Jina documentation before enabling adapters.

**Final decision rule:** Establish what transfers, at what dimensionality, with what contextual specificity and computational cost. A useful approximate shared memory is distinct from reliable autonomous symbolic grounding. Preserve negative results and keep experimental defaults disabled.
