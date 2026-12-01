# Cycle 3 results

Increasing dimensionality and training coverage enables useful cross-model
**concept retrieval in this benchmark**, but does not establish reliable
model-independent grounding. Full-width transfer retains 90.5–98.1% of its target
model's native MRR and decisively improves over 16D. Native memory and independent
score fusion still offer better primary retrieval utility. Contextual sense
selection, unknown handling and usable calibrated coverage remain inadequate.
Keep ontology discovery, autonomous grounding and reliability routing disabled.

## What ran

The preregistration was committed at `9f4081b`, and the layer/pooling selection
at `e0c61c2` before final scoring. Three independently trained 768-wide
checkpoints were used: BERT-base, RoBERTa-base and the retrieval-trained MPNet
sentence encoder. Their pretraining sources are not independent. The fixed
protocol and model/license details are in [the protocol](cycle-3-protocol.md) and
[reproduction instructions](cycle-3-reproduction.md).

The corpus contains 77,432 eligible training mentions across 16,813 contexts and
200 documents, sufficient for three nested 50k samples. Each 50k sample contains
125–135 documents and about 10.9–11.3k contexts; mentions are not independent
sentences. Development and calibration each contain 2,400 mentions, from 34 and
28 documents respectively. Final evaluation contains 2,400 mentions from 80
other documents: 2,072 known-sense queries and 328 withheld-sense/unknown-expression
queries, against 1,477 independently constructed WordNet definition prototypes.

The final set covers 160 expressions; 149 have multiple observed senses and 123
have at least two observed contexts for each of two senses. It includes 962 noun,
778 verb, 407 adjective and 253 adverb mentions, 23 proper nouns, 13 multiword
mentions, 476 mentions in negation-containing contexts and 374 in modality-
containing contexts. These last counts do not certify scope interpretation.
The 237-query preceding-sentence supplement is a paired context-window control,
not extra independent observations. See [the corpus record](cycle-3-corpus.json).

All 600 directed layer/pooling pilot comparisons and all **630** directed
size/dimension/seed fits ran. The grid crosses 1k/5k/10k/25k/50k with
16/32/64/128/256/512/768 dimensions and seeds 0/1/2. Full width uses no PCA,
truncation or padding. There is no 1024D checkpoint in this selection. The report
contains 128 calibrated configurations, every attempted primary control,
absolute document/expression bootstrap intervals and paired differences.

## Width and coverage change the result

The primary endpoint is ungated known-sense MRR, before an unknown/acceptance
choice, at seed 0 and 50k training mentions. Accuracy here is raw known-sense
Recall@1, not calibrated acceptance accuracy. Intervals below are nominal 95%
paired document bootstrap intervals, with 1,000 replicates over 80 documents.
Expression-cluster intervals also favor full width in all six directions.

| Source → target memory | 16D MRR | 768D MRR | Paired MRR gain [95% interval] | 768D accuracy | Target-native MRR retained |
| --- | ---: | ---: | --- | ---: | ---: |
| BERT → RoBERTa | 0.075 | 0.390 | +0.315 [0.292, 0.342] | 20.8% | 96.3% |
| BERT → MPNet | 0.131 | 0.388 | +0.257 [0.233, 0.278] | 19.5% | 93.6% |
| RoBERTa → BERT | 0.106 | 0.401 | +0.296 [0.273, 0.320] | 20.0% | 96.4% |
| RoBERTa → MPNet | 0.090 | 0.390 | +0.300 [0.277, 0.320] | 19.2% | 94.2% |
| MPNet → BERT | 0.204 | 0.408 | +0.204 [0.178, 0.233] | 22.0% | 98.1% |
| MPNet → RoBERTa | 0.105 | 0.367 | +0.262 [0.235, 0.292] | 18.5% | 90.5% |

Native BERT/RoBERTa/MPNet MRR is 0.416/0.405/0.415; native score fusion reaches
0.443 with three query encoders. Aligned fusion reaches 0.406–0.415 with the same
three query encoders, losing 0.028–0.037 MRR to native fusion; all three paired
intervals exclude zero. Single-source transfer uses one query encoder and a
fixed target inventory. Five of six primary directions fall within the
predeclared exploratory .05 MRR noninferiority margin to the target native
reference at the lower confidence bound; MPNet → RoBERTa does not. This is not
an operational acceptance decision or a multiplicity-adjusted claim.

Averaged descriptively over six directions and three grouped seeds, full-width
MRR rises from 0.360 at 1k to 0.384/0.388/0.390/0.391 at 5k/10k/25k/50k.
Most gains occur before 10k. At 50k, 16D retains only 14.9%, 18.6% and 14.0% of
held-out centered energy; 256D retains about 76–80%, and 512D about 94–95%.
Energy retention and semantic correctness remain different quantities.

![Dimensionality and paired uncertainty](figures/cycle-3-dimensions.svg)

[Training-size curves](figures/cycle-3-samples.svg),
[training versus held-out energy](figures/cycle-3-energy.svg), and
[directed native/transfer matrix](figures/cycle-3-transfer.svg).

Reduced PCA-space cosine also centers scoring, whereas the primary native-space
map restores the target mean. Explicitly exploratory controls isolate that
choice: full width still improves over 16D by 0.191–0.309 MRR with centered cosine
in both cases. Against 16D queries lifted back into the unchanged native target
inventory, the full-width gains are 0.313–0.357. Every corresponding paired
interval excludes zero. These controls were specified after the primary width
results, so they strengthen interpretation without becoming preregistered
confirmatory evidence. [Detailed controls](cycle-3-projection-controls.json).

## Interoperability has limits

Random orthogonal controls yield MRR 0.004–0.020, shuffled-pair fits 0.004–0.013,
and raw identity maps 0.003–0.008. Learned transfer clearly exceeds these
controls. Ridge reaches 0.381–0.410; rotation does not demonstrate a systematic
advantage. For MPNet → RoBERTa, ridge beats rotation by 0.024 MRR, with the paired
rotation-minus-ridge interval [-0.033, -0.014]. Other primary rotation/ridge
intervals include zero.

Every primary centered cross-covariance has numerical rank **767**, with effective
rank about 273–301 at the declared tolerance. The 768×768 orthogonal matrices are
therefore not uniquely identified over the entire space. Singular spectra,
covariance ranks, condition diagnostics, residuals, determinant, orthogonality
and grouped-seed stability are recorded; a square SVD result alone is not evidence
for a unique full-space map. [Singular spectra](figures/cycle-3-spectrum.svg).

Paired-query geometry looks much stronger than concept retrieval: exact-pair
Recall@1 is 55.8–91.9%, and paired cosine 0.734–0.852. These use separately encoded
target oracle queries, never features supplied to single-source transfer.
They do not establish correct sense retrieval from independent definitions.

Development functional selection chose layer 1 for every model, with mean
pooling for BERT/RoBERTa and first-token pooling for MPNet. Geometry selection
instead chose layers 6/6/3 with mean pooling. The latter's final transfer MRR
ranges from 0.344 to 0.441 and exceeds the primary choice in three directions.
The 1k functional pilot is not necessarily optimal at 50k. Layer/pooling rankings
and geometric similarity therefore should not be treated as interchangeable or
stable across training sizes. [All pilot heatmaps](figures/cycle-3-layers.svg).
MPNet's intended final sentence mean gives MRR 0.075 on this mention task; that
is a separate sentence-output control, not a judgment of its intended retrieval
use cases.

A stronger, explicitly exploratory zero-encoder frequency prior obtains 52.8%
gated known-sense accuracy and MRR 0.687, using only training expression/sense
counts. Primary native gated accuracy is 22.1–24.0%, and native fusion 24.9%.
The frequency prior uses training sense labels that the Procrustes fit does not
use; it is an informative supervised prior, not an equal-information comparison.
This control was added after the width sweep and is reported only under alias
gating. It is not compared as an ungated neural method. On the fixed 240-query
preprocessing subset, isolated-word native retrieval even exceeds full context
for BERT and MPNet. Together these findings suggest much of the interoperability
is lexical; they do not demonstrate strong contextual sense reasoning.
Definition targets also appear at prefix positions, unlike many query targets;
position effects have not been isolated from lexical/context effects.
[Frequency control](cycle-3-lexical-frequency.json),
[preprocessing and window results](cycle-3-diagnostics.json).

## Calibration and contextual evidence

Primary transfer detects 54.0–65.9% of unknown cases, with NLL 2.92–3.33 and ECE
0.032–0.062. Its raw known-sense accuracy is only 18.5–22.0%. At the fixed .8
confidence threshold, **known commitment coverage is zero** for all six primary
transfers and all primary native/fusion references. Zero confident false
grounding is therefore abstention, not useful safe autonomy. At lower thresholds,
accepted known commitments have high error rates. Full precision/recall, AUROC,
average precision, Brier, macro F1 and risk/coverage are in the machine report.

![Open-set and coverage results](figures/cycle-3-open-set.svg)

Historical progressive fixtures retain exactly zero replay posterior drift across
all tested native, transferred and incremental streams. Full-context correction
accuracy is 12.5–31.3% for native single models and 18.8–50.0% for transfers. With
gold coreference, disjoint clue packets and explicit atomic retractions,
incremental native correction accuracy rises to 68.8–93.8%. This is a bounded
comparison under an assumed conditional-independence model and authored correction
annotations, not automatic semantic inference. Every tested progressive method
still has **zero withheld-sense recall**. Negation remains weak.

The automatic extractor recovers 99.46% of annotated final spans, but none of the
13 multiword spans. Precision is not identifiable from incompletely annotated
SemCor text. Gold spans isolate the primary alignment experiment from these
errors; automatic relational/coreference inference and actual PLN were not run.

## Transitivity and runtime checks

Two-hop transfer differs from direct transfer by -0.0091 to +0.0016 MRR. Two
directions have negative intervals excluding zero; none has a positive interval
excluding zero. Development-selected routing chooses two indirect paths, both
worse on final data. Keep routing experimental. Joint canonical maps obtain
MRR 0.365–0.405; their built-in cycle consistency is not functional evidence.
The report includes all directed triangles, two-edge/triangle return cycles,
matrix/offset errors, output errors and retrieval comparisons.
[Path comparisons](figures/cycle-3-paths.svg).

A live verification loaded only BERT as the query encoder, transformed its native
vector into a stored RoBERTa inventory, and exercised checkpoint/replay handling.
There was one source encoder pass and **zero target query encoder passes**. The
original vector was preserved; batch versus live vector error was 7.75e-7 and
replay drift exactly zero. The measured source call took 0.107 s and the reference
map/inventory/provenance path 0.656 s, excluding model loading. This single,
concurrent-machine measurement includes Python/serialization bookkeeping and
does not show a latency benefit. [Verification record](cycle-3-verification.json).

## Leakage, scope and reproducibility

Document and annotated-target partitions, exact duplicates and cross-split
5-shingle near duplicates are checked. A later surface audit found unannotated
reserved-expression occurrences: the original training pool contained 6 contexts
with “believe”, 34 with “industry” and 65 with “point”. Thus the primary expression
track is a target-level holdout, not guaranteed unseen lexical content.

An explicitly exploratory stem-filtered refit removes 219 training contexts
(935 mentions), retains 50k training mentions and the frozen representations,
and changes all-final MRR by at most 0.0021. The four-expression subset remains
too small for broad unseen-expression claims: 60 queries, of which 55 are known.
Development selection was not rerun, and pretrained-model exposure is unknown.
The held-out-concept track has only 74 observations; the learned-domain track
has 1,766, all within SemCor/Brown. Do not equate these with general cross-domain
or unseen-concept grounding. [Audit](cycle-3-leakage-audit.json),
[filtered sensitivity](cycle-3-leakage-sensitivity.json).

Three extraction runs took 349/344/349 s, with roughly 1.4–1.5 GiB peak RSS.
Development selection took 310 s. The primary sweep, controls and calibration
took 1,160 s with 7.24 GiB peak RSS. The primary run recorded about 25.43 GiB of
local artifacts; weights, text and vectors remain outside Git. All primary grid
points completed on CPU, so no compute block or small-pilot substitution was
needed. Unused randomly initialized RoBERTa pooler warnings do not affect the
token states or sentence-mean outputs evaluated here; that pooler is never used.

The initial 59 tests and current 83 tests pass; source manifests rebuild
identically, representation checksums verify, and isolated-checkout validation
is recorded with the commands in [reproduction](cycle-3-reproduction.md).
The reference is the directly inspected
[Stanford blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key),
not a separately available reproduction package. Its generative activation swaps
and this contextual encoder retrieval task are distinct. Cycle 1/2 artifacts and
negative findings remain intact. No runtime default, service deployment or
ontology promotion was enabled.

## Research decision

The original low-dimensional result understated functional interoperability.
Full width and greater training coverage produce useful approximate access to
another model's fixed concept memory. They do **not** make concept grounding
model-independent, nor establish an advantage over native memory or ordinary
score fusion. The tested rotation also does not consistently beat a linear map.

The next cycle should preserve full-width controls while testing sense-balanced
contextual discrimination beyond lexical priors, layer selection at larger
training sizes, stronger source/domain and lexical holdouts, multiword mentions,
and unknown calibration with nonzero useful coverage. Explicit correction and
coreference evidence deserve further testing before automatic ontology discovery.

[Complete machine report](cycle-3-report.json),
[failure census](cycle-3-failure-census.json), and
[work-package/gate status](cycle-3-package-matrix.md).
