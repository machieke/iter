# Cycle 3 preregistration

Frozen before new corpus extraction, representation selection or final metrics.
Baseline: `17e4fae62e6a3a13ea9df4d2bf076e0250c7f9ce`, branch
`research/semantic-perception`. The user's remote override is **fork**, which
points to `machieke/iter`; do not push this cycle to `origin`.

## Question and interpretation

Can a query encoded only by A retrieve a sense from definitions encoded only by
B after a training-only map? The primary comparison is centered, unprojected
768-dimensional orthogonal transfer versus 16-dimensional independently fitted
PCA followed by orthogonal transfer, on identical queries. Native retrieval,
projection without alignment, and score fusion distinguish semantic utility,
compression and ensembling. Negative results are valid. No runtime default,
ontology discovery, autonomous grounding or PLN claim is introduced.

The primary source is Cheng, Liu, Yau and Ré,
[Plato's Key, 25 November 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key),
sections 1–2 and Figures 2–4. It describes centered Procrustes with global
Frobenius-norm scaling, subject-grouped splits, and functional layer selection.
Its factual activation-swap experiment reports 4%, 74% and 87% median retention
at 16, 256 and 512 components relative to native widths 1,536–5,120. No separate
paper, code or dataset is linked from the primary post inspected here; an exact
reproduction is unavailable. This cycle adapts the method to encoder mention
retrieval, not activation injection or Jacobian alignment. Least-squares and
norm-ratio scales are separate controls.

## Environment and budget

Initial environment: Xeon W-2225, 4 physical/8 logical CPU cores, 78 GiB RAM
(61 GiB available), 191 GiB disk available. NVIDIA driver is unavailable and
PyTorch is CPU-only. Python 3.11.14, NumPy 2.4.6, torch 2.15.0+cpu,
transformers 4.57.3, tokenizers 0.22.2. Save the complete package/environment
manifest and model/tokenizer file hashes. All 59 baseline tests pass. Cycle 2
cached reproduction differs only at floating-point rounding precision.

Use at most four CPU threads for extraction, two for linear algebra, 16 GiB
working memory and 30 GiB new artifacts. Benchmark throughput before the large
run. The initial local budget is six hours of wall-clock compute, with at most
three hours per extraction stage. Stop at a completed shard on budget/resource
failure, retain resumable caches, and mark unrun packages blocked explicitly.
A pilot never satisfies the 50k/full-width validation gate. Do not select smaller
widths or change models because of final metrics. No paid services or deployment.

## Models and exact representations

Use the following three checkpoints, all 12 layers and native width 768:

| Model | Revision | License |
| --- | --- | --- |
| google-bert/bert-base-uncased | 86b5e0934494bd15c9632b12f734a8a67f723594 | Apache-2.0 |
| FacebookAI/roberta-base | e2da8e2f811d1448a5b465c236feacd80ffbac7b | MIT |
| sentence-transformers/all-mpnet-base-v2 | e8c3b32edf5434bc2275fc9bab85f82640a19130 | Apache-2.0 |

Verify using the pinned configurations and model cards. These are separately
trained weights, not disjoint pretraining corpora: BERT/RoBERTa share masked-LM
ancestry and text sources; the sentence encoder fine-tunes microsoft/mpnet-base
on sentence pairs. Do not describe that fine-tune as independent of its parent.
Use safetensors, fast offset tokenizers and `trust_remote_code=False`.

Extract complete bounded sentence contexts, pooling gold character spans; no
silent truncation. Relative depths .10/.25/.50/.75/1 map to layers 1/3/6/9/12
(nearest integer, ties upward), with mean and first-token pooling. First-token
is a positional control, not a syntactic-head claim. Whole-sentence attention
mask mean at the final MPNet layer is a separate intended-output control, not a
mention representation. Raw pooled states are retained; cosine normalization is
at scoring time. IDs include model/revision/tokenizer versions, layer, pooling,
normalization, context preprocessing, width and cache format. Cache float32
arrays in content-addressed, resumable shards; fit covariance in float64 batches.
Isolated-word and marked-target inputs are separate control spaces. Historical
models remain regression controls through Cycle 2 reproduction.

## Corpus and partitions

Use public SemCor 3.0 with WordNet 3.0 definitions, pinned download hashes and
source metadata. Keep raw text and vectors local. NLTK distributes SemCor under
the Princeton terms, whereas its underlying Brown corpus has noncommercial-use
terms; preserve both notices and document this distinction. Do not publish a
derived text dataset. If the source cannot be accessed or its use is incompatible,
mark authentic-corpus evaluation blocked rather than replace it with fixtures.

Target 50,000 annotated paired mention observations, nested at 1k/5k/10k/25k/50k
for fixed seeds 0/1/2, ordered by document then observation hashes. Multiple spans
in one sentence are dependent; report documents, contexts, expressions and senses.
Keep complete sentence windows up to 100 whitespace tokens; longer sentences are
excluded before encoding. Tokenizer overflow is an explicit exclusion, never
clipped. Retain nouns, verbs, adjectives, adverbs, entities and multiword spans
when annotation is unambiguous. Record missing/unsupported sense mappings.

Reserve Brown category `j` (learned text) as the held-out-domain track. Other
documents are assigned by SHA256 bucket (mod 10): 0–6 alignment, 7 development,
8 calibration, 9 final. Expressions with hash mod 40 == 0 are held out from
alignment/development/calibration; synsets with hash mod 50 == 0 are held-out
concepts. Exclude entire training/development/calibration contexts containing
these reserved annotations, so surrounding text cannot leak them. Track labels
distinguish document, expression, concept and domain generalization; track
intersections are reported and not presented as independent experiments.

Select up to 160 ambiguous evaluation expressions deterministically by available
annotated sense/context counts and hashed ties, requiring two senses with two
contexts each when available. This is corpus construction, not model selection.
Also retain reserved-expression/concept cases and unknown expressions. Build
inventory definitions from WordNet, independently of query contexts; no query
is its own prototype. Withhold senses by synset hash mod 7 == 0 and expressions
by hash mod 37 == 0. Remove these senses/expressions from the inventory for every
method; retain an explicit unknown candidate. Cap each nontraining partition at
2,400 observations with expression-balanced deterministic sampling. Record
shortfalls instead of silently relaxing criteria. Inventory definitions for
held-out concepts are test-time resources only, never alignment/calibration data.

Normalize and hash contexts, eliminate exact duplicate contexts across documents,
and remove near duplicates (token 5-shingle Jaccard >= .8) across partitions.
Save immutable split/label manifests before final encoding/evaluation. Report
known pretraining-source overlap as unknown; this tests cross-model fitting
generalization, not guaranteed model-pretraining novelty. SemCor is the external
WSD benchmark; no second benchmark is implied.

## Staging and selection

1. Construct and freeze manifests; benchmark extraction. Extract all ten
   layer/pooling representations in the same forward pass where possible.
2. Pilot layer/pooling selection uses the first 1k training mentions (seed 0)
   and development queries only. Compare every directed source/target pair of
   the ten representations. Primary selection metric: ungated known-sense MRR;
   tie-break by gated accuracy, then layer index and pooling name. Select one
   compatible representation per model by coordinate ascent on average directed
   development MRR, starting at final-layer mean, at most three passes. This
   keeps triangle endpoints compatible. Report the full pairwise heatmaps and
   geometry-selected (paired cosine) control. Lock selections before final runs.
3. Sweep dimensions 16/32/64/128/256/512/768 against all available nested sizes
   and seeds. Primary is seed 0, largest completed requested training size, 768D.
   Native 768D uses no PCA, padding or truncation. 1024+ is inapplicable to the
   selected checkpoints. Report every attempted configuration and runtime.
4. Fit calibration solely on calibration queries; final evaluation is a locked
   run. Never choose a favorable final method, size, dimension or threshold.

## Maps, controls and measurements

Row vectors: Xc.T @ Yc = U S V.T, R = U @ V.T. Primary affine map is
(x - training_mean_A) @ R + training_mean_B. Compare uncentered orthogonal,
proper rotation, norm-ratio scale, least-squares positive scale, and ridge
(lambda .01 * trace(Xc.T@Xc)/d). Also identity, seed-matched random orthogonal,
and shuffled-pair fits. Track source/target/cross numerical and effective ranks,
spectra, condition numbers, residuals, determinant, orthogonality and stability.
Square SVD output does not imply identified directions; diagnose rank deficiency.

For reduced widths, fit independent training-only PCA in each model. Measure
training and held-out centered energy separately, neighborhood overlap and native
semantic utility before rotation. Native-space definitions are projected using
the same target transform; independent PCA retrieval never compares unrelated
bases as if aligned. Report native A/B retrieval, uniform lexical prior, native
score fusion, independent PCA retrieval/fusion, single-source aligned transfer,
and aligned fusion separately. Matching candidate policies/inventory apply.

Primary endpoint: ungated known-sense MRR with paired document and expression
bootstrap intervals (1,000 replicates, seed 0). Also report gated disambiguation,
accuracy, macro F1, Recall@1/5/10, wrong-sense retrieval, unknown precision/recall,
AUROC/AP, NLL, Brier, ECE and risk/coverage. Fit score temperature and unknown
intercept with regularization on calibration only, separately per representation,
map and candidate policy; report unknown-class absence instead of inventing
calibration evidence. Fixed acceptance confidence .8. Noninferiority is exploratory
with a predeclared absolute MRR margin .05; no automatic enablement follows.
Report paired differences versus 16D, native A, native B and controls. Ratios are
secondary and null for zero denominators. Geometry is secondary.

Transfer execution receives only an A query encoder plus precomputed B inventory
and a map; it cannot call B on the query. B oracle vectors are generated in a
separate evaluation stage. Report encoder passes, latency, fitting time, peak RSS
and artifact size. Keep transformed copies tied to the same observation IDs.

## Paths, memory and gates

Fit all directed pairs independently. Compare all direct/two-hop paths and return
cycles at compatible layer/pooling endpoints; compose complete affine maps.
Directed graph edges carry exact space/transform IDs, domain, uncertainty and
cost. Compare direct, fixed two-hop and development-selected complete paths,
at most two hops with no repeated vertices. Do not multiply edge accuracies.
Compare a training-only generalized Procrustes canonical reference; distinguish
its algebraic cycle consistency from independently fitted paths. Keep routing
experimental unless held-out functional comparisons support it.

Progressive correction/replay/negation fixtures from Cycle 2 are historical
regression data, not fresh evidence. Extend bounded diagnostics with explicit
relation/coreference provenance where feasible; label authored cases separately
from authentic sentences. Compare snapshot replacement and disjoint incremental
evidence, retaining retractions/dependencies and original vectors. No implicit
claim of actual PLN execution. Automatic span extraction is a separate diagnostic.

Required gates: baseline and new math/leakage/provenance/registry/transfer/path/
replay tests, pinned manifests, full-width rank diagnostics, controls, reports,
fresh-checkout verification where feasible, and verified push to fork. Each work
package is completed/partial/blocked with exact omissions. Preserve earlier
artifacts and negative findings. Any implementation amendment is recorded before
its final evaluation; never retrofit the protocol to observed outcomes.

## Implementation details locked before final scoring

The array calibrator fits a nonnegative standardized cosine coefficient and an
unknown intercept by damped Newton optimization, L2 regularization .001 and at
most 80 iterations. Standardization and fitting use calibration data only.
Reserved held-out concept/alias definitions are excluded even as negative
calibration candidates; queries whose known label is thereby excluded are
omitted, never relabeled unknown. Report these counts. Full calibration metrics
cover all primary controls and the 16D contrast; the entire dimension/sample
grid reports retrieval, paired uncertainty, rank and energy curves.

Bound isolated-word and marked-target native controls to 240 final queries
selected by observation hash, with all inventory definitions transformed in the
same way. These are native preprocessing controls: fitting new cross-model maps
for them is outside the initial compute allocation. Report the full-context
native reference on exactly the same subset. Progressive diagnostics reuse all
180 historical prefixes; they cannot be counted as fresh final observations.
Neither supplemental diagnostic selects the primary model, layer or route.

For the bounded incremental comparison, supply an authored `describes` relation
and coreference target for each historical clue. Encode `alias: clue text`
without earlier clues, treating the alias as conditioning information rather
than an observation. Fit a separate calibrator on calibration-expression packets;
do not reuse snapshot calibration. Distinct message IDs are assumed conditionally
independent for this diagnostic; that assumption is reported, not established.
Replay contributes no new packet. Explicit correction annotations retract all
superseded clue records in one atomic replacement. Compare the three native
single-encoder incremental streams with their full-context snapshot results;
do not accumulate multiple encoders or mapped copies as independent evidence.

Secondary context-window supplement, specified after the primary selection lock
but before running this supplement: on the same hashed 240-query control subset,
prepend the preceding complete SemCor sentence from the same held-out document.
Skip unavailable or overlong predecessors and tokenizer-overflow windows with
explicit counts. Preserve spaced-word reconstruction, native width and target
character offsets. Compare native and fixed primary transfer maps on the common
eligible subset, without retuning. This is a context-distribution diagnostic on
existing held-out observations, not an additional independent test set or a
change to the primary sentence-based experiment.

Post-primary exploratory control: after inspecting the completed width sweep,
add a stronger alias-gated frequency prior using only the seed-0 50k alignment
labels. Score each candidate with log(1 + training count for expression/sense),
fit the same calibration-only temperature/intercept, and retain unknown. Report
this separately as a zero-encoder gated diagnostic; it is not preregistered
confirmatory evidence and does not change primary comparisons or selection.

Post-primary exploratory scoring controls: report full-width centered cosine
for native and transferred queries, and 16D mapped queries lifted through the
target PCA basis and training mean into the unchanged native target inventory.
These distinguish the PCA-space centering change from compression. Fit the same
seed-0 50k training data and calibration-only confidence models; compare on the
same final observations without changing selection or the primary endpoint.
Report these as exploratory because their exact implementation was specified
after primary width results were available.

Post-audit exploratory sensitivity: the primary manifest excludes reserved
annotated targets, but SemCor's partly unannotated contexts can still contain
their surface forms. Audit and report these occurrences. Remove every training
context containing an English Snowball-stem sequence matching one of the four
reserved final expressions, select a new grouped seed-0 50k prefix from the
remaining frozen manifest, and refit the six full-width maps. Retain the original
locked representations; report paired retrieval changes on the same final
observations and four-expression subset. Do not reuse confidence/routing models
with the new maps or claim fresh confirmatory labels or zero pretraining exposure.
