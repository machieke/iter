# Cycle 3 work packages and decision gates

The 50k/native-width primary experiment completed on CPU. No small synthetic
pilot is substituted for it. “Completed” below describes the stated experiment
or engineering package; it does not mean the research hypothesis succeeded.
See [results](cycle-3-results.md), [protocol and amendments](cycle-3-protocol.md),
and [exact commands](cycle-3-reproduction.md).

| Package | Status | Evidence and remaining limits |
| --- | --- | --- |
| WP01 baseline and preregistration | Completed; exact Stanford reproduction unavailable | Baseline `17e4fae`; 59 original tests; Cycle 2 reproduction agrees below 1e-12; protocol `9f4081b`; selection `e0c61c2` precedes final metrics. The primary Stanford blog was inspected directly, but no separately linked paper/code/data reproduction package was found. This is an adaptation. |
| WP02 model selection and extraction | Completed within declared model scope | Three pinned 768-wide checkpoints, distinct BERT/RoBERTa/MPNet architectures and recorded shared lineage; five depths × two span pools; MPNet sentence mean separately evaluated; safe loading, exact tokenizer/file hashes, float32 shards, no truncation failures. Isolated/marked controls are native-only; transfer across changed marker preprocessing was not fitted. No 1024+ checkpoint selected. |
| WP03 corpus and leakage controls | Completed primary corpus; partial generalization coverage | Three nested 50k samples; 2,400 final mentions, 160 expressions, 123 with two contexts per two senses; document/annotated-target splits and duplicate checks; frozen text-free manifest. Only 13 final multiword mentions, four held-out expressions and 74 held-out-concept observations. Primary expression holdout permits incidental unannotated context exposure; audit and exploratory stem-filtered 50k refit are reported. Pretraining exposure is unknown. One corpus collection and its genres are not broad source-domain generalization. |
| WP04 full-dimensional alignment | Completed | Native 768D row-vector orthogonal maps without PCA/padding/truncation; centered/uncentered, proper rotation, norm/least-squares scales, ridge and identity controls; float64 covariance; affine composition and immutable registry. Rank 767 is explicitly diagnosed rather than claimed uniquely identified. Rectangular preservation is mathematically tested, not a new unequal-width model experiment. |
| WP05 dimensions and sample size | Completed primary grid; exploratory scoring supplements | All 630 directed configurations at seven dimensions × five sizes × three grouped seeds; training/held-out energy, ranks, neighborhoods, group counts, timing/RSS/artifacts and paired intervals. Additional centered-cosine and native-memory reconstruction controls expose the PCA scoring change and are labeled post-primary exploratory. |
| WP06 functional semantic transfer | Completed evaluation; grounding gate unmet | All six directions, fixed target-native definition memory, separately encoded target oracle, 128 calibrated primary/control configurations, gated/ungated policies, unknown candidate, predictive/open-set/risk metrics, document/expression bootstrap intervals and failure census. Live source-only execution verified. Target-native retrieval and score fusion remain stronger; .8 known-commitment coverage is zero. |
| WP07 layer and pooling | Completed staged selection; scaling interaction unresolved | 600 development comparisons and a compatible coordinate-ascent lock; geometric selection control differs and wins three final directions at 50k. A 1k pilot is not necessarily the best layer selection for 50k. No final-label reselection. |
| WP08 transitivity and graph | Completed experimental prototype; routing gate unmet | Independently fitted direct/two-hop paths, all directed triangles and return cycles; complete affine maps; measured complete-path development selection, uncertainty/cost/domain/space IDs; live graph checks; generalized canonical reference. No validated routing gain, so routing remains experimental. |
| WP09 memory and open set | Completed bounded contract/diagnostic work; semantic inference partial | Raw native-space configuration is explicit; original vectors and canonical replay provenance retained; atomic named retractions; source-only target memory and checkpoint checks. Historical progressive snapshots versus gold-coreference disjoint clues tested with separate calibration and declared independence assumptions. Unknown recall remains zero on those fixtures. No automatic relation/coreference correctness or actual PeTTa/PLN validation is claimed. |
| WP10 reproducibility and publication | Completed engineering checks; publication verified separately | 83 regression/math/leakage/provenance/path/replay tests, independent manifest rebuild, cached-array checksums, pinned assets, full reports/figures and isolated checkout verification. No defaults activated, paid services used, raw dataset published, service deployed or history rewritten. Commit/push receipt is checked against the fork branch SHA. |

## Research gates

| Gate | Decision |
| --- | --- |
| Full-width benefit over 16D | Supported for this benchmark: all six paired document and expression intervals favor full width. Exploratory scoring controls preserve that conclusion after separating centering and reconstruction. |
| Functional interoperability | Supported as approximate concept retrieval: 90.5–98.1% of target-native MRR, clearly above random/shuffled controls. This does not imply reliable sense grounding. |
| Rotation-specific benefit | Unmet: no consistent advantage over ridge; aligned fusion loses to independent native fusion at matched query-encoder count. |
| Useful transitivity/routing | Composition largely retains retrieval, but no final positive routing gain is established; two selected indirect paths regress. No runtime routing enablement. |
| Calibrated autonomous grounding | Unmet: primary .8 known-commitment coverage is zero; historical unknown senses are all missed. No ontology promotion or autonomous grounding enablement. |

## Explicit omissions and interpretation boundaries

There is no compute/resource block on the requested 50k/768D primary grid. The
unavailable separately linked Stanford reproduction package blocks exact
reproduction, not this adaptation. No claim is made to reproduce activation
injection, Jacobian alignment or a generative model's factual memory.

Additional source-disjoint WSD collections, broad multiword coverage, strict
zero-semantic/pretraining-exposure holdouts, 1024+ models, pretrained checkpoint
families beyond the selected three, automatic relational/coreference inference,
and actual PLN integration remain unvalidated. Gold coreference/retraction
annotations in the incremental diagnostic are inputs, not inferred achievements.

The stronger lexical-frequency prior, scoring-isolation controls and incidental-
exposure sensitivity are explicitly exploratory additions after primary width
results. The authentic preceding-sentence supplement was specified after the
primary selection lock but before its own run. None changes primary outcomes,
selects new primary hyperparameters, supplies new independent final labels or
overwrites earlier negative findings.
