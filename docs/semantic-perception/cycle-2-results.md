# Cycle 2: evidence accumulation, calibrated disambiguation and alignment

Date: 2026-12-01. The [protocol](cycle-2-protocol.md) was written before running
the new evaluation. The [machine-readable report](cycle-2-report.json) contains
all calibration-fold results, projection sizes, controls, stage metrics and
confidence intervals. No ontology-discovery features were added in this cycle.

The main outcome is a clearer set of failure modes. Standardized raw-score
calibration modestly improves probability loss on these fixtures. Richer
relative features become overconfident in some unresolved contexts. Alignment
does not establish an advantage over independent PCA score fusion, and all
tested methods fail to identify the withheld senses. The earlier smoke result
therefore remains insufficient grounds to prefer aligned retrieval.

## Data and evaluation boundaries

The 60 previously inspected cycle-1 contexts are development/alignment training
data. Twelve new expressions yield 180 progressive context prefixes: 60 from four
calibration expressions and 120 from eight fresh evaluation expressions. All
stages of an expression remain together. The known inventory has two definitions
per expression; a third sense is withheld for unknown detection. Known concepts'
definitions are available during retrieval, including evaluation concepts.

Each known-sense sequence tests an ambiguous mention, an initial clue, another
clue, an explicit replay, conflicting evidence, a correction and a separate
negated contrast. Ambiguous/conflicting stages have soft targets of .5/.5 over
the two known senses. Unknown is reserved for the third withheld sense. These
soft targets express the fixture's intended uncertainty, not empirically
measured language probabilities. There are 88 hard-label and 32 soft-label
evaluation prefixes; the many correlated prefixes are not 120 independent cases.

The same BERT Tiny, ALBERT and RoBERTa checkpoints encode each prefix before
pooling the original mention. Each model required 192 forward passes including
24 inventory definitions and 168 distinct normal/raw-repeat contexts. All
selection of calibration regularization used leave-one-calibration-expression-
out folds over .01, .1 and 1. No final evaluation scores selected model weights,
projection size, regularization or an acceptance threshold.

## Contextual evidence behavior

The implementation now replaces contextual evidence atomically, retaining both
the old and new records. This prevents a temporary reset to priors from
invalidating a conclusion whose actual posterior did not change. Candidate-set
changes retire incompatible likelihood vectors. Confidence-only revisions also
invalidate dependent conclusions, and copies of one calibrated observation
cannot overweight contradictory evidence in the same dependence group.

Explicit replay provenance canonicalizes the repeated text for encoding while
preserving both source envelopes and their offsets. Identical text without that
provenance remains distinct. On evaluation sequences, canonical replay changed
the posterior by exactly zero. Ignoring provenance and encoding the repetition
as new text changed some probabilities by up to .13029 for native fusion and
.03918 for aligned fusion. This is an encoder/context effect, not independent
corroborating evidence.

The B3/B4 context-snapshot memory runs checkpoint after each stage. They reproduce
the corresponding fresh contextual posterior exactly, retain one active snapshot
per sequence, and keep evidence confidence at the declared .5 rather than
increasing it merely because models or context windows overlap. This is an
implementation invariant, not an additional performance gain for memory.

The actual persistent worker also processed four messages through the three
native encoders and version-2 calibration, with zero drift after the replay.
Its [integration report](cycle-2-worker-report.json) is separate from held-out
benchmark metrics. It uses already evaluated fixtures.

## Calibration and disambiguation

| Configuration | Cross entropy, all stages ↓ | Accuracy, hard labels ↑ | Hard-label NLL ↓ | Hard-label ECE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native fusion, legacy raw-score calibration | .88659 | .6477 | .9309 | .1756 |
| Native fusion, standardized raw-score calibration | .86563 | .6477 | .9031 | .1423 |
| Single native model, relative features | .86553 | .6250 | .8631 | .0633 |
| Native fusion, relative features | .94150 | .6477 | .8946 | .1538 |
| Independent PCA fusion, dimension 16 | .86079 | .6136 | .8425 | .1308 |
| Aligned fusion, dimension 16 | .89134 | .5682 | .9111 | .0826 |

The standardized raw-score fit has paired cross-entropy difference −.02097 versus
the legacy fit, with an expression-bootstrap interval [−.02658, −.01597]. The
ranking and accuracy are unchanged; the probabilities are modestly less poor.
This result uses eight authored expressions and cannot establish general
out-of-domain calibration. All standardized fits converged numerically; optimizer
convergence alone is not evidence that confidence is reliable.

The relative-feature native fusion has cross-entropy difference +.05491 versus
legacy, interval [−.08493, .23318]. It assigns at least .8 probability to a known
sense in 25% of initially ambiguous prefixes and 43.75% of conflict prefixes.
The primary aligned configuration makes no such high-confidence commitments,
but its lower ECE does not imply better discrimination or useful coverage. The
report includes selective risk/coverage curves with a fixed .8 threshold.

For native fusion, relative features increase the corrected sense's probability
by .17832 on average, but correction accuracy remains only 50%. Standardized
raw-score calibration increases it by .02781, also with 50% correction accuracy.
Negated-contrast accuracy is only 43.75% for both native-fusion fits. Extra context
can change a belief without resolving it correctly.

**Every tested configuration has zero recall on the eight withheld senses.**
This is different from abstaining on ambiguous known alternatives. It is the
strongest reason to defer automatic concept discovery and confident grounding.
The calibration set has only four withheld-sense examples; the experiment does
not determine whether data coverage, feature choice or the encoders themselves
are primarily responsible. No follow-up tuning used these final labels.

## Cross-model alignment quality

The primary maps use independently fitted, training-only PCA projections of
dimension 16 and centered orthogonal alignment. Reference model 0 was fixed in
the protocol. Dimensions 8/24 and ridge are reported as sensitivity checks rather
than selected winners. Exact matching uses 24 clean held-out contexts (two known
senses plus a withheld sense per expression).

| Direction | Recall@1 | MRR | Shuffled-pair mean MRR | Random-rotation mean MRR |
| --- | ---: | ---: | ---: | ---: |
| BERT → ALBERT | .167 | .335 | .150 | .128 |
| BERT → RoBERTa | .167 | .285 | .170 | .135 |
| ALBERT → BERT | .125 | .322 | .159 | .139 |
| ALBERT → RoBERTa | .167 | .309 | .187 | .216 |
| RoBERTa → BERT | .042 | .221 | .206 | .134 |
| RoBERTa → ALBERT | .250 | .398 | .192 | .178 |

Controls use three fixed seeds per direction. Learned alignment generally beats
these controls, but absolute retrieval remains weak and direction-dependent.
RoBERTa→BERT barely exceeds the shuffled-pair mean. Neighbor-set overlap at five
neighbors is about .38–.49. In some directions, 37.5% of queries choose the same
target neighbor. The report additionally records wrong-sense retrieval and
relative reconstruction error; a favorable average cosine is not sufficient.

The training projections transfer poorly: dimension 16 retains only 32.6%, 17.9%
and 15.2% of held-out centered energy for BERT, ALBERT and RoBERTa respectively.
This uses training centers and no test fitting. It is a substantial projection
confound, distinct from the quality of the subsequent orthogonal map. Increasing
dimension to 24 raises retention to only 40.9%, 21.5% and 18.9%.

Aligned fusion minus native fusion has cross-entropy difference −.05016, interval
[−.21405, .08862]. Aligned fusion minus **independent PCA fusion** is +.03055,
interval [−.04907, .08873]. Neither comparison supports a reliable alignment
benefit. The original smoke comparison lacked this independent PCA control.

Indirect paths sometimes help and sometimes hurt: BERT→RoBERTa direct MRR is .285
and via ALBERT is .338. ALBERT→BERT direct MRR is .322 and via RoBERTa is .297.
RoBERTa→ALBERT direct MRR is .398 and via BERT is .288. All three
independently fitted triangular cycles and the full direct/indirect metrics are
reported. Cycle error alone does not establish semantic consistency.

## Decisions and next evidence needed

- Keep ontology-discovery expansion deferred. Unknown-sense detection, negation
  and corrections are too weak to justify concept promotion.
- Retain the evidence/replay correctness fixes and the optional, versioned
  standardized fitter. Do not silently replace an existing calibration artifact
  or activate relative features/alignment by default.
- Prioritize more diverse calibration sequences, stronger unknown-sense
  coverage, and explicit source/retraction annotations. Separate independent
  observations from overlapping context snapshots. Natural-language contradiction
  handling remains a model limitation, not a solved bookkeeping issue.
- Expand alignment training coverage and measure held-out projection loss before
  optimizing rotations. Preserve native/PCA score-fusion controls and grouped
  evaluation. The current evidence favors caution about a shared semantic space.

The fixed protocol and negative findings are retained. Results remain limited by
hand-authored examples, shared scaffolding, subjective soft labels, a fixed small
concept inventory, partially overlapping model pretraining data and eight
evaluation expressions. These are research diagnostics, not deployment approval
or fulfillment of the original full acceptance criteria.
