# Cycle 2: contextual evidence, calibration and alignment

Recorded before running the new evaluation. No ontology-discovery features are
part of this cycle. Models, revisions and pooling remain those from cycle 1.

## Questions and fixed comparisons

1. Can progressive context change a previous interpretation without counting
   overlapping snapshots or repeats as independent evidence? Test atomic evidence
   replacement, repeat invariance, conflicting clues, and explicit corrections.
2. Is the weak calibration partly an optimization/feature-scaling problem?
   Compare the legacy fitter with a standardized regularized log-linear fitter,
   then candidate-relative features. Use probability distributions over known
   senses for genuinely ambiguous examples; reserve unknown for a withheld sense.
3. Does alignment preserve semantic distinctions beyond projection and ensembling?
   Compare native score fusion, independent PCA score fusion, and aligned fusion.
   Measure all model pairs, direct versus indirect paths, sense retrieval,
   neighborhood agreement and hub concentration. Include shuffled-pair and random
   orthogonal controls. Never infer semantic correctness from cycle consistency.

## Data separation

The entire 60-context cycle-1 corpus is now development/alignment training data;
its previously inspected test examples are no longer treated as fresh holdout.
Twelve new expressions have two defined inventory senses and a third withheld
sense each. Four expressions supply calibration sequences; eight supply final
evaluation sequences. Entire expressions and all their stages stay in one split.
Definitions are the fixed retrieval inventory, including held-out concept names;
this is known-inventory disambiguation with withheld-sense detection.

For each known sense, test: an ambiguous mention; a first clue; an additional
clue; an explicit replay of the same observation; incompatible evidence; an
explicit correction; and a negated contrast. Also test one withheld-sense context
per expression. Each prefix is encoded before pooling the original mention.
Stage labels, gold senses and template names are never model features. The
replay is represented in provenance and shares canonical offsets; it is not
silently treated as a fresh independent observation. A raw-repeat ablation
measures the encoder effect of ignoring that provenance.

## Analysis choices fixed before evaluation

- Primary alignment: training-only PCA dimension 16, centered orthogonal maps,
  reference model 0. Report dimensions 8 and 24 and ridge as sensitivity checks,
  not as post-hoc replacements for the primary result.
- Fit calibration using only calibration expressions. Select regularization
  from .01, .1, 1 using leave-one-expression-out calibration folds, then refit on
  all calibration expressions. Evaluation data never enters preprocessing,
  weight fitting, hyperparameter selection or acceptance-threshold selection.
- Compare legacy raw-score calibration, standardized raw-score calibration and
  relative-score calibration. Confidence threshold .8 is fixed. Evidence
  confidence remains separate metadata; calibration does not establish source
  reliability or verify a claim about the world.
- Report hard-label accuracy/F1, NLL, Brier, ECE, unknown precision/recall,
  known-concept selective coverage/risk, and soft-target cross entropy for
  ambiguous/conflicting stages. Report revision and correction success and
  probability/entropy changes per stage, not only final accuracy.
- Use paired bootstrap intervals over expressions (seed 0, 1000 replicates),
  keeping all stages of an expression together. Report shuffled/random alignment
  controls for seeds 0, 1 and 2. These quantify finite-fixture uncertainty, not
  human-language generalization.
- Do not tune against final scores. A negative result is an acceptable outcome.

This remains an authored diagnostic corpus. Repeated scaffolding and human label
judgments limit external validity. Calibration across real domains, parser or
coreference correctness, and autonomous evidence verification are outside this
cycle. [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) motivates measuring
calibration separately from accuracy; this experiment tests its own log-linear
calibration implementation rather than claiming that paper validates it.
