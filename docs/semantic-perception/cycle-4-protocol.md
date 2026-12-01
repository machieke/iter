# Cycle 4 preregistration

Frozen on 2026-12-01 before fresh final labels or scores are inspected. Baseline:
`22ad7e194683483b33b6f5c9d53d533df4f4ac30`. The user authorized execution and
publication to the configured fork of `machieke/iter`, research branch only.
Earlier final results are development/regression evidence, never fresh holdout.

## Questions, endpoints and gates

The primary endpoint is macro sense-balanced top-1 accuracy: average within each
known sense, then within each expression having at least two observed known
senses, then across expressions. Report the eligible expression/sense counts.
The candidates for this endpoint are the independently constructed inventory's
aliases for the expression. Ungated MRR/Recall@K, all-known accuracy, same-token
pair margins and improvement over isolated input are secondary. No final label
may construct an inventory, reference, map, threshold or selected representation.

Six directed 1024D transfer comparisons form one primary family; residual versus
absolute comparisons form a second. Use 1,000 paired document and expression
cluster bootstrap replicates, seed 0. Report nominal 95% intervals and conservative
Bonferroni 99.167% intervals for each six-comparison family. Other comparisons are
explicitly exploratory. Report absolute values as well as native-retention ratios.

Lock these research targets without later relaxation: native high-width improvement
over matched compressed/768D controls; transfer MRR noninferiority margin .05;
positive residual-minus-absolute sense-balanced interval; incremental correction
gain with replay drift <=1e-10; unknown recall >=.70 at precision >=.80; known
commitment coverage >=.20 with selective error <=.05. Confidence .8 is also
reported for continuity. Zero coverage is not success. Gates do not authorize
autonomous grounding, ontology expansion or default routing.

## Models, precision and resources

The exact initial revisions and dimensions are in
[cycle4-models.json](../../experiments/semantic/cycle4-models.json). Primary models
are Qwen3-Embedding-0.6B, BGE-M3 and mxbai-embed-large-v1, all hidden/output 1024.
The high-width attempt is Qwen3-Embedding-4B, native 2560. Qwen 8B is native 4096
and a conditional second high-width tier. Qwen variants share family lineage;
Mixedbread uses BERT ancestry and BGE uses XLM-R. Independent checkpoints do not
imply disjoint pretraining corpora. Retain all three Cycle 3 768D controls.

Local CPU inference uses float32, four physical cores, no quantization. Assets
are revision-pinned and hashed. Safetensors is preferred; BGE publishes PyTorch
weights and will use the restricted `weights_only=True` loader, never arbitrary
pickle execution. No remote model code, automatic download, paid API, corpus
upload, service deployment or credential changes. Provider documentation and
public model downloads are read-only research access. All raw text, weights and
vectors remain under ignored `.semantic/cycle-4/`.

Observed resources: Xeon W-2225, 4 physical/8 logical cores, 78 GiB RAM (about
61 GiB initially available), 166 GiB free disk, no working NVIDIA driver. Keep
peak RSS below 48 GiB and additional artifacts below 80 GiB. Measure warm batch
throughput before estimating full extraction. Primary three-model extraction
tier allows four CPU wall-hours; high-width tier allows four additional hours.
If extrapolated cost exceeds a tier, first reduce redundant views/batching and
stream caches; record a bounded native-width pilot separately and mark the full
cell blocked, never passed. A smaller pilot cannot replace a 50k result. Qwen 8B,
100k and additional model families are deferred if these tiers consume the budget.
Model downloads total approximately 12 GB for the first four checkpoints.

## Corpus and sealing

Rebuild SemCor from its previously pinned public archive with a new Cycle 4
document hash split: modulo 10, 0--7 training, 8 development, 9 calibration.
Select nested document-grouped 1k/5k/10k/25k/50k mentions, seeds 0/1/2. Keep the
union required by those samples. Cap natural context length at 100 whitespace
tokens before tokenizer checks; never silently truncate a target. Select up to
2,400 development and 2,400 calibration mentions by stable hash and expression/
sense round-robin. New final sources must not contribute to any of these choices.

Build the definition inventory from the 800 most frequent training expressions
having multiple WordNet senses plus up to 200 training multiword expressions,
with deterministic hash tie-breaking. Use all WordNet 3.0 senses for these
expressions except senses hash-modulo-7 equal to zero; expression modulo 37 zero
is an unknown-expression track. Exclude these annotated withheld targets from
alignment/prototype training; audit incidental words, stems and aliases in the
remaining context. Definitions, training-example centroids and supervised
frequency/probe references are separate tracks. No final-statistics centroid.

Attempt the standard all-words WSD collection from the author distribution and
a checksum-pinned mirror if the original host remains unavailable. SemEval
2013/2015 are the strict new-source primary track (Wikipedia/biomedical sources
versus SemCor/Brown); Senseval2/3 are a separately labeled supplementary track,
subject to document and source-overlap auditing. Do not silently call all these
sources disjoint. The requested 5k final mentions/200 ambiguous expressions/
200 multiword/500 unknown counts are targets; report actual gaps after deduplication.
Use the licensed WiC v1.0 package as a separate same-token same/different-sense
benchmark, preserving test labels as sealed and grouping repeated expressions
and contexts. WiC pairs are not labeled WordNet concept retrieval observations
and are not necessarily minimal edits. Target at least 500 such paired examples.

The original WSD host currently returns a TLS hostname mismatch/HTTP 503. Record
source availability and licenses before use; unavailable licensed data is a
data block, not permission to fabricate natural examples. Authored progressive,
negation, modality and correction fixtures remain explicitly synthetic diagnostics.

Deduplicate normalized exact text and cross-split 5-shingle Jaccard >=.8; remove
fresh-query collisions with training, calibration, definitions and older inspected
fixtures. Freeze text-free IDs, split assignments, offsets, labels and hashes.
Data-preparation code can read labels for deterministic packaging and aggregate
coverage; development/selection code cannot load sealed final labels. Commit a
selection lock before the evaluator opens the final label file. Pretraining
exposure remains unknown.

## Representation selection and extraction

Exact identities include model/revision/tokenizer hash, hidden and output widths,
layer, pooling, projection, normalization, precision, instruction and representation
type. Preserve original vectors. Track A pools native target token states; Qwen
states are causal and must not be called bidirectional late chunking. Track B
uses the model's intended final pooling and query/document instructions. Track C
places an explicitly marked target at the end of a full-context query. Track D
requires a documented contextual-chunk API and is NOT RUN without authorization.

Compare depths 10/25/50/75/100% (nearest layer, deduplicate) and mean/first/last
span pools. No syntactic-head claim without a head annotation. At each of 5k and
25k, rank the 15 views by development sense-balanced retrieval against matched
training-example prototypes and independent definitions, equally weighted.
Take the two best views per model per size; evaluate all retained source/target
pairs with functional transfer on development. Choose one common view per model
by deterministic coordinate ascent, maximizing mean directed sense accuracy at
25k; report the 5k choice separately. Ties: shallower layer, mean, first, last.
Geometric selection is only a secondary control. No all-layer Cartesian sweep.

Cache pilot vectors for 25k plus development/prototypes; after locking extract
only selected views for remaining training and final data. Reuse shared-context
forward passes across spans. Compare native final outputs and marked-target
outputs separately, with explicit instructions. Verify suffix evidence, target
position/length/case, left/right padding, EOS/last token, complete offsets,
multiword spans, context windows, isolated words and neutral matched-position
carriers on a fixed hash-selected diagnostic subset, never to reselect on final.

## Alignment and controls

Primary absolute maps: all six 1024D directions, all five sizes, three grouped
seeds (90 fits), centered orthogonal row-vector Procrustes without PCA. At 50k
seed 0 compare uncentered, proper, positive norm/least-squares scale, ridge
(lambda .01 of covariance trace/width), identity, random and shuffled fits.
Use float64 accumulated moments/SVD, report full singular spectrum, rank,
effective rank, condition, residuals and seed stability; benchmark float32 apply.

High-width: both directions between 2560D Qwen and each 1024D model, same five
sizes at seed 0, with 50k seeds 1/2 if feasible. Rectangular maps obey the correct
one-sided orthogonality and are never called invertible rotations. Compare ridge
and shared-space projection. Report the 4096D tier as completed/blocked/deferred.

Representative dimension sweep: Qwen0.6B/BGE in both directions at 50k, three
seeds, valid 16/64/128/256/512/768/1024 widths, training-only PCA and fixed random
projection. Compare supported MRL only for intended final Qwen/Mixedbread output;
never truncate arbitrary span states and call it MRL. At high width include valid
1536/2048/2560 (and 3072/4096 only if 8B runs). Preserve centered-scoring and lifted
query/native-inventory controls, energy and rank diagnostics. List every planned
cell/status and reason for omissions rather than quietly reducing the grid.

Each transfer query is encoded only by A against fixed B-native inventory.
B-query encodings are offline oracles, never transfer features. Compare A/B native,
matched-count native/aligned fusion, independent projection, lexical-frequency
prior, training-supervised linear probe and both candidate policies.

## Residuals, displacement and paths

Compare isolated lexical, neutral matched-position carrier, and training-only
lexeme centroid references. Explicitly distinguish raw subtraction, normalized
before subtraction and normalized after subtraction; zero vectors abstain.
Fit absolute maps applied to differences, independent residual maps and independent
paired-displacement maps. Deltas use only the linear part, never an affine offset.
Construct target residual prototypes with the same reference policy from independent
definitions/training examples. Choose hybrid weights from {0,.25,.5,.75,1} on
development only. Include no-context/shuffled-context/shuffled-delta/random controls,
lexical identity probes, direction cosine and same-token functional margins.
Residual primary contrasts are six 50k seed-0 directions; seed/normalization/
reference variants and displacement diagnostics are exploratory.

For all three representation types test independently fitted direct/two-hop paths,
return cycles, exact-space registry, complete development-validated paths and
canonical joint alignment. Include unequal-width rank loss. Routing stays disabled
without positive held-out utility, noninferior risk and measured cost.

## Calibration, evidence and actual runtime

Fit likelihood and open-set models only on calibration data. Select regularization
and thresholds only on development, with exact inventory/candidate/space/map IDs.
Compare absolute score, margin, prototype dispersion, residual compatibility and
density against simple thresholds/priors. Report precision/recall, AUROC/AUPRC,
NLL/Brier/ECE, risk/coverage, .8 continuity results and clustered intervals.

Evidence packets carry stable observation/source IDs, hypotheses, polarity,
modality/scope/time, dependencies/correlation groups, calibration/path IDs and
retractions. Test replay/idempotence, confidence-only invalidation, atomic and
transitive retraction, persistence and candidate changes. Use conservative pooling
for dependent observations; no cosine/delta-as-probability conversion. Compare
snapshots, disjoint clues, deltas, hybrids and gold oracle; label automatic
coreference/qualifier errors separately. Measure affected-only revisions, encoder
passes, memory growth, long histories and accuracy/compute tradeoffs.

Exercise the existing persistent worker, budgets, cancellation, restart, original
channel delivery on failure and source-only transfer. Inspect the existing local
PeTTa installation and run real PLN compatibility/coreference/retraction examples
if usable, with calibrated conversion distinct from posterior and truth confidence.
Mocked bridge tests alone cannot pass actual PLN. No external service installation.

## Publication

Record cold/warm loads, batch token throughput, p50/p95 latency, transfer/retrieval/
IPC cost, RSS and disk, actual API cost (zero without authorization). Publish exact
commands, hashes, capability/plan status matrices, all positive/negative outcomes,
curves and failure census. Reproduce manifests and selected primary fits from a
fresh checkout with float64 tolerance 1e-8, float32 inference tolerance 1e-4;
bootstrap summaries tolerance 1e-10 when using identical vectors. Reuse pinned
weights/environment transparently. Commit coherent packages and push only to the
authorized fork, without force; verify Git and available GitHub API SHAs.

## Pre-selection implementation amendment, 2026-12-01

The two-view shortlist has only eight common assignments. Enumerate all eight
instead of choosing a single coordinate-ascent starting point; the objective,
shortlist and tie-breaking remain fixed. This amendment precedes any selection
scores and final-label access. Pilot caches after the initial Qwen cache use
compact observation indexing to avoid allocating unextracted rows. This changes
storage only. The first Qwen cache remains readable with its explicit index format.

The pinned WSD mirror is the `raganato-v0.1.0.zip` release from
`alvations/pywsd-datasets`, SHA256
`94cdba10b04cc420d36dcf747e0562be8b5e3173c2d5d6febe6441d0ca2e5f62`.
It contains the original Raganato evaluation README and task citations. The
author distribution expressly offers these datasets for research evaluation and
requests citation; it does not supply a blanket redistribution license. Use is
local research only, preserving original task terms; no raw WSD text is published.
WiC v1.0 is CC BY-NC 4.0, SHA256
`f1a2fb67d903c5b9b1180f1035d4228f7c0254e8f5f868d556235457046bd4b2`.
The constructed strict-source subset has 2,660 mentions; the separate combined
collection has 6,791. Do not report the combined count as the strict-source count.

## Pre-final implementation details, 2026-12-01

These details are fixed before opening final labels. Development native shortlist
scores for the first two 1024D models are already available; no primary common-view
selection or final score is available at this amendment.

- The 2560D checkpoint uses the same five-depth/three-pool native shortlist at
  5k and 25k. Its top two native views are compared in all six rectangular
  directions against the already locked three primary views. Choose its single
  view by mean development functional accuracy at 25k; publish a separate lock.
  The full high-width grid has five sample sizes at seed 0 and 50k at seeds 1/2.
  High-width extraction uses two threads and batches of 16 after the initial
  batch-of-four benchmark showed substantial CPU contention.
- Fit residual and displacement maps without an intercept. The independently
  sampled same-lexeme context transitions are a displacement diagnostic, not
  progressive conversational evidence. The fixed neutral carrier is `The text
  mentions WORD in a sentence.`; it does not match each original target position.
  Treat the missing matched-position carrier as a coverage gap, not an equivalent
  completed control. References for unseen training-centroid lexemes use the global
  training mean and report fallback coverage.
- Known-class inverse temperatures use {1,2,4,8,16,32,64}; the open-set logistic
  classifier uses maximum score, margin, mean of up to five inventory neighbors,
  log candidate count and an intercept, with fixed regularization .01. The local
  neighborhood mean is a density proxy, not a population density estimate.
  Development threshold grids are 0:.01:1. Select the greatest unknown recall
  subject to precision .8 and greatest known coverage subject to selective error
  .05. An infeasible constraint produces no commitments, not a passed safety gate.
- Correctly instructed output and marked-target comparisons use a bounded 5k
  paired training subset. Whole-message output is not late chunking. Qwen's query
  instruction is `Given a sentence, retrieve relevant definitions.` in its
  documented Instruct/Query format; Mixedbread uses its documented retrieval
  prefix. Prototype documents receive no query instruction.
- Fresh incremental diagnostics contain eight authored polysemous expressions,
  four for likelihood calibration and four held out by expression, with both
  sense directions. Report these separately from natural WSD and WiC. All clues
  from the same speaker share a correlation group. Automatic unresolved
  coreference abstains; gold coreference and retractions remain a separate arm.
  These diagnostics do not establish naturally calibrated negation or reliability.
- Actual PeTTa inference tests authored compatibility graphs, withdrawal and
  re-inference. The explicit truth-to-likelihood conversion is fitted on a
  separately identified synthetic Bernoulli diagnostic. This validates conversion
  plumbing, not natural-language truth calibration or autonomous grounding.

## Numerical and resource clarification before final scoring, 2026-12-01

The 2560D extraction first covers the complete seed-0 nested grid through 50k,
all calibration/development/final inputs, and the unchanged inventory. Extracting
the union of three seeds would add many new contexts. Additional high-width seeds
remain conditional on the four-hour high-width tier and are explicitly marked
deferred if their observations are absent; three primary 1024D seeds are retained.
High-width 1536/2048/2560 PCA/random-projection controls keep the 1024D partner's
actual width and use rectangular maps. Unprompted high-width final-output MRL is
labeled separately from correctly instructed retrieval.

Padding/single-batch parity checks observed float32 differences below 1e-4. The
authored progressive displacement diagnostic therefore treats changes below
1e-4 times max(current vector norm, 1) as numerical zero. Replays reuse the
original transition rather than treating a duplicate as a new zero displacement.
The general float64 difference contract retains its explicit caller-supplied
tolerance. Primary sense-balanced grouping uses the first acceptable in-inventory
gold sense, avoiding a withheld first annotation when another annotation is known;
this changes none of the development rows or locked selection choices.

The additional WiC five-shingle audit found zero near-duplicate pairs after the
original exact/context/expression exclusions: 2580 development, 557 calibration
and 773 evaluation pairs remain. WiC selection labels are written to a separate
development/calibration-only file. No final WiC labels enter threshold selection.

## Bounded high-width tier amendment, 2026-12-01, before final scoring

At 15:51 UTC, the measured recent high-width throughput was 15.25 unpadded
tokens/second. Completing the remaining 25k pilot was projected to require
12,197 seconds, compared with 10,209 seconds remaining until the high-width
tier deadline, 18:41:58 UTC. Completing even a 25k final cache required an
estimated 16,756 seconds. These are forecasts under shared CPU load.

Preserve the interrupted 25k cache and verify every reused shard checksum.
Complete the predefined nested 5k seed-0 pilot, retaining all 15 native views,
development inputs and inventory. Select its view by the original six-direction
functional development objective, then attempt all final/calibration inputs at
native 2560 width. Use batches of 32 to amortize weight access. The original
four-hour deadline includes the interrupted work; restarting does not reset it.
Report 1k/5k rectangular fits and matched-size controls separately if completed.
The 10k/25k/50k high-width cells and additional seeds remain blocked/deferred
unless their exact predefined samples actually finish within the tier. A 5k
result cannot pass the original 50k high-width gate. The three-model primary
1024D grid and its committed representation choices are unchanged.

A second forecast at 16:13 UTC projects 10,207 seconds to finish the 5k pilot
plus all final/calibration queries, against 8,905 remaining tier seconds. Keep
all final queries and development cases, but bound high-width calibration to
512 observations selected by the stable hash of their IDs. This uses no labels
for subsampling. Primary 1024D calibration remains 2,400 observations. Report
the different calibration sample sizes explicitly; high-width open-set results
are exploratory and are not a matched-calibration superiority claim. No new
threshold or representation is chosen using final results.

The frozen inventory audit also found 200 hash-reserved expression aliases in
WordNet synonym lists, affecting 66 final mentions. Preserve the frozen inventory
and label this exposure; this benchmark cannot establish entirely unseen-lexeme
generalization. No final scores or labels motivated either amendment.

Before final scoring, the implementation review corrected two diagnostics:
random-projection retained energy is measured from its own projected training
vectors, and expression bootstrap replicates preserve repeated cluster draws
as separate units in the macro statistic. Document-bootstrap replicates retain
within-expression sense reweighting. These corrections change neither the
development selection objective nor the locked thresholds/gates. Artifact hashes
for maps, references, projections and auxiliary caches enter calibration identity.

For the bounded high-width final extraction, if the development-selected layer
precedes the final layer, verify full-forward versus early-exit vectors on three
real inputs within `1e-5` and stop after that selected layer. This preserves the
native 2560D representation while omitting the optional unprompted final-output
MRL cells, which must be marked resource-blocked. If selection chooses the final
layer, retain both pools at no additional transformer cost. The selection rule
does not reward a shallower layer or use final results to choose this mitigation.

Rectangular SVD maps maximize cross-covariance trace under the stated one-sided
orthogonality constraint. For a wider source than target, this is not in general
the least-squares minimizer of paired reconstruction error when source covariance
is anisotropic; report the actual reconstruction error and compare ridge/shared
projections. Square and expanding maps retain the usual orthogonal least-squares
interpretation. Reverse rectangular fits on the same pairs can enforce a low-width
identity return algebraically, while the high-width return loses rank; neither
property establishes semantic grounding.

Zero compatibility rows abstain from known commitments and receive zero
closed-set retrieval credit, avoiding arbitrary first-candidate tie credit for
zero differences. Their calibrated posterior is retained rather than replaced
by categorical unknown certainty. This decision eligibility rule is fixed before
calibration/final scoring; the reported zero-row count makes it inspectable.

2026-12-01 17:34 UTC, before high-width selection or final scoring: the bounded
Qwen 4B full extraction uses batch size 64 rather than 32. The 5k pilot retains
batch size 32. This is a compute mitigation within the same 18:41:58 UTC deadline;
it does not change selected views, native width, query IDs, calibration size or
gates. Full-forward/early-exit parity remains required before extraction.

2026-12-01 17:57 UTC, after the high-width development selection lock and before
final scoring: layer 4/first allows the selected native-span cache to finish
well within the original high-width tier. Attempt the already-planned unprompted
final-output MRL curves in a separate `high-output` cache, reusing the completed
pilot's training/development/definition vectors and encoding every final query.
This auxiliary cache has zero calibration cases: its MRL curves are raw retrieval
and sense metrics, with no fitted open-set probabilities or new selection. The
main high-width cache retains its 512 calibration cases. Evaluate this optional
cache only if it completes before the same 18:41:58 UTC deadline. No high-width
50k gate is replaced by these bounded results.

### Inventory diagnostic amendment — 2026-12-01 18:27 UTC

Before final labels are opened, add an exploratory, inventory-only audit of
same-head definition prototypes to explain the measured FP32 ranking sensitivity.
For all repeated identical head strings, report quantiles of maximum absolute,
relative L2 and cosine differences from the first prototype, for every selected
native view and completed intended document-output cache. Causal first-token
states cannot observe definitions placed after the head. This diagnostic uses
existing caches, does not alter selection, inventory, calibration, thresholds or
gates, and does not claim that distinct vectors establish semantic grounding.

### Final-label integrity correction — 2026-12-01 18:48 UTC

The first scoring attempt at `e13c3e3` revealed reused raw WSD IDs across source
archives. There were 1,274 duplicated identifiers and 1,929 excess observations;
a dictionary keyed by raw ID had overwritten 1,928 label records. The attempt
was stopped and retained locally as invalid. Its scores are not Cycle 4 results.

Rebuild from the same pinned archives with source-prefixed observation and context
IDs. Require unique observations, consistent contexts and exact final-label
coverage. Every non-final row, inventory entry, query text/span and row position
is byte/structure-equivalent to the original input. Cached vectors and all fitted
matrices therefore remain valid under an explicit, verified ID binding. The
776-method manifest, primary calibration input hash and every auxiliary locked
artifact checksum are unchanged. Retain the original selection/calibration locks;
there is no new model selection, threshold, inventory or gate choice. WiC data
and its rerun near-duplicate exclusions are unchanged.

The corrected corpus and binding report are committed before rescoring. This is
an openly documented integrity repair after an invalid final attempt, not a
claim that no final scores had ever been observed. The final report uses only
corrected scores. See `cycle-4-corpus-id-repair.json` for hashes and invariants.
