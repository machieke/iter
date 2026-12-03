# Cycle 8 implementation decisions before final exposure

These details refine the committed protocol without changing endpoints, populations,
margins or selection rules. Final annotations remain sealed.

The full PSD treatment uses `L = I + .45 K / (1 + ||K||F)`. It explores a bounded
full-matrix neighborhood of identity, not all PSD matrices. Its singular values
are bounded between .55 and 1.45. Diagonal factors use `exp(2 tanh(d))`; the
rank-32 factor adds `U / (1 + ||U||F)`. These analytic bounds satisfy the declared
floor and condition cap before the exported Cholesky equivalence check.

Students use unit native inputs and a weighted concatenation of the three native
views. The training-only score standard deviations set the weights. Full teacher
score constants cancel in softmax but remain in the recorded formula. Student
cosines are multiplied by the fixed sum of inverse variance weights before the
declared temperature. Rectangular ridge uses centered training queries and a
.001 penalty; residual adapters start from this ridge with rank 32. The shared
query/prototype treatment has a 256-dimensional destination, initialized using
a seed-specific Gaussian teacher projection and its ridge-projected query map.
Only its two projection matrices are trained. This bounds its parameter and
index costs. Native supervised controls project queries into their own frozen
prototype space. Supervised and distillation variants receive the same teacher,
student-hard, random and gold candidate-pool construction; the supervised losses
use gold labels, not teacher probabilities. Teacher negative mining is disclosed
as training access. No learned method has a per-concept bias. Analytical seeds
are identical fits, retained as explicit seed-paired controls.

Numerical jobs use one BLAS thread while native inference is serialized. Shared
host contention is measured in wall time. Full-distribution admission uses the
first complete fixed-budget learned fit and a conservative remaining-grid
forecast; an incomplete fit never counts as a completed cell.

Secondary fixed-prefix comparisons use a family of 65 eligible model/basis/width
contrasts (13 model/basis combinations, five widths), averaging the three seeds.
The four primary BGE PSD router contrasts retain their own preregistered family.
Unsupported MRL contracts remain unavailable. A failed initial width-selection
attempt referenced the Cycle 8 directory instead of the frozen Cycle 7 registry;
its receipt is preserved and the corrected attempt uses the same frozen arrays.

The equal-budget encoder-routing control uses text length, candidate count,
expression token count and span position before encoding. Five connected
source/expression development folds estimate native reciprocal-rank utility;
a fixed grid of cost penalties selects the highest out-of-fold utility within
the strongest development native's measured pilot mean encoder budget. Direct
query timing includes routing, one encoder and native search. Actual cost parity
within one percent and staying within the reference budget are separate checks;
the nominal constraint does not guarantee either. No final labels select routes.

Relation diagnostics classify eight training-selected Wikidata predicates plus
NONE for a fixed source-indexed occurrence/pair inventory. Missing scope remains
UNKNOWN. Inverse-pair components have two variables and 81 exact assignments;
these bounded diagnostics do not implement a general lexical ConceptID graph.
Same-context unary observations enter a single tempered composite factor, and
training-derived inverse-relation compatibility is a separate factor. Actual
pinned PLN deduction consumes the bounded pairwise support; this is not a full
joint PLN graph solver. Its strength/confidence conversion is calibrated apart
from development factor-weight selection. Document-bootstrap known-relation
macro and accuracy contrasts use four comparisons per automatic/oracle arm.
Missing independent lexical and scope annotation blocks H4 regardless of these
diagnostic results. Failed inputs receive zero correctness, NLL -log(1e-12) and
Brier 2, rather than receiving credit for a NONE or unknown prediction.

Episodic timing includes dispatch, SQLite snapshot reads/deserialization and the
conditional prediction. All policies receive precomputed contextual features;
original observation extraction and offline snapshot construction are separate.
This is a task-slot memory action, not an implemented neural anytime controller.
Selective risk uses nonempty accepted states and conservative bounds; zero
acceptance cannot satisfy the quality/cost gate. Real clarification is absent.

Held-out positive query concepts and expressions are reported separately from
offline prototype exposure. Teacher inventories may contain final concepts;
this is disclosed and is not a held-out-inventory claim. Direct student timing
uses fresh query forwards without result caching, with startup and offline
prototype work separate. The three native controls and router are also timed.
Existing weights and dependencies are reused; this is not independent replication.

Cost-gate uncertainty bootstraps the ratio of summed treatment/reference costs,
with separate document/expression clusters (dialogue clusters for episodic
timing), 2,000 replicates and the declared families. Both the point estimate and
interval therefore estimate total cost saving. An unweighted average of each
query's relative saving is not substituted for this ratio. This refinement was
made before any final labels or direct student latency outcomes were available.

Pre-final review tightened checkpoint integrity: shard filenames bind the exact
model, ordered pair IDs and vector checksum; remapping intact vectors to other
pair IDs is rejected. Initialization requires exactly two model entries, copies
caller-owned identity data, checks the persisted deadline arithmetic and rejects
orphaned shards when the original identity is absent. Identity creation fsyncs
the parent directory. Corruption/resume tests cover these cases. No high-width
forward or fitted stage was added by this repair.

For relation-classification scoring, NONE means no registered predicate for the
capped pair. The frozen NLI scorer uses a broader no-supported-relation hypothesis;
unregistered relations can therefore create a modeling mismatch. This is a
declared limitation of the fixed scorer, not evidence that an unannotated relation
is false. The final report separates rejected reference/predicate/scope packets,
over-budget inputs and malformed JSON, and reports learned coreference link
precision separately from typed-relation F1. No scorer input or parameter is
changed by this reporting clarification.
