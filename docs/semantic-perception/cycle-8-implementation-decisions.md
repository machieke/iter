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
