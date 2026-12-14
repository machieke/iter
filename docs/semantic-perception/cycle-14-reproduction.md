# Cycle 14 reproduction

Use `machieke/iter`, branch `research/semantic-perception`, and the verified `fork`
remote. The published baseline is `b943f1379880fb32105060ecd572a5e41ac2e152`.
The original historical component guard belongs to
`cfe32f08e416c0a25f2dcbb25f991e5605c3c864`; the Cycle13 cache repair is
`58ac527803e23a166272e42fa19a01fd4f64bd90`. Do not modify those older locks.

Cycle14 semantics, models, selected treatments, data/encoder contracts, timing
boundaries and gates were frozen before final access at
`99c49f0a036cf2b516ab267a0c027b57882d8ce4`. Operational recovery commits
`81756747b796dcf6a331aa838ffb1a806444825f` and
`3c9ba45a6b0158e565f69f2766cf796737f32cd5` add monitoring, fixed source partitions,
matrix resumption and a development readback audit. They do not alter any frozen
semantic source or threshold. Later report scripts only read retained evidence.

## Environment and assets

The [package matrix](cycle-14-package-matrix.md) records the reused environment.
The PeTTa and easypy revisions must be clean and pinned. Model, corpus and feature
assets are local and ignored by Git; the model/encoder/data/selection locks identify
their required bytes. Relative asset paths resolve against the profile manifest,
which resolves against the configuration file. A missing/incompatible asset is an
explicit configuration failure, never permission to substitute a cheaper profile.

For fresh source validation, use a detached worktree and link the existing research
environment and authorized local assets. This reproduces a source checkout with
reused assets; it does not establish a fresh installation. Verify the hashes in
`cycle-14-selection.json` before any final-label access. Frozen numerical verification
reconstructs both selected fits and all six corpus/label/manifest hashes.

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle14_verify --mode numerical --output .semantic/cycle-14/REPRO-numerical
.venv-semantic/bin/python -m experiments.semantic.cycle14_verify --mode neural --output .semantic/cycle-14/REPRO-neural
```

Run substantive commands through the supervisor below, with unique names/output
directories. The direct commands above identify the payloads, not an exemption from
resource admission. Existing attempt names and output directories are immutable.

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle14_supervise \
  --root .semantic/cycle-14 --name REPRO-unique --inference --timeout 600 -- \
  taskset -c 0-3 .venv-semantic/bin/python -m experiments.semantic.cycle14_verify \
  --mode neural --output .semantic/cycle-14/REPRO-neural
```

The original cycle's absolute windows must not be reset. A later independent
replication needs its own declared root/windows and archived evidence, with the same
semantic locks; do not overwrite this run to manufacture a new admission window.
Source paths in the frozen drivers assume the repository working directory. The
profile-loader tests separately verify startup from a different working directory.

## Experimental reconstruction

1. Reproduce the 347-test published baseline in a clean detached checkout. Reproduce
   exact component summaries under the original Cycle13 frozen revision using
   `cycle14_historical`; exclude only nondeterministic `seconds` from that comparison.
2. `cycle14_corpus` reconstructs exposure-aware cohorts. Training/calibration/development
   reuse legitimate material; all earlier final populations remain regression.
   Fresh role labels are sealed and opened only after the committed source guard.
3. `cycle14_role_fits` encodes legitimate training heads, fits syntax/context ridge
   families and runs the fixed seed diagnostics. `cycle14_relations` uses the pinned
   compatible positive-pair features for its single evidence-interaction family.
   Consult the model lock and immutable job commands for exact grids and outputs.
4. `cycle14_roles --split development` and `cycle14_relations --split development`
   produce development decisions. The selection lock retains the operational
   reference, picks context-10-0/independent for the role comparison and
   evidence-100-0 for relation research; the combined arm is not admitted.
5. `cycle14_roles --split final` evaluates54 fresh sources through native propositions.
   `cycle14_components --split regression` evaluates36 exposed sources with each
   complete integrated pipeline. For this interrupted execution, combine only the
   partitions in [execution recovery](cycle-14-execution-recovery.md). Never select
   records by their scores. Overlapping role records must match exactly except time
   and charged cache/forward reuse.
6. `cycle14_matrix` executes all24 cells of the runtime lock. Original14 complete
   trials, the interrupted fifteenth attempt, and ten resumed trials are all retained.
   `cycle14_matrix_resume` preserves the locked order and all timing/profile choices.
   Report recovered completed-cell statistics separately from the failed original
   all-attempt progress gate.
7. `cycle14_runtime` compares actual configured worker output to offline native output
   for reference, role-only and relation-only profiles. `cycle14_scenarios` verifies
  15 authored scenarios, full feature eviction/rebuild, restart, replay, cancellation,
   stale publication, lost acknowledgement and informative PLN support withdrawal.
8. `cycle14_oracles`, `cycle14_readback_audit` and `cycle14_error_audit` diagnose native
   admission, attachment, repeated-role readback and directed/multilabel relation
   errors. The supplemental all-Participants readback does not replace frozen scores.
9. `cycle14_report --mode evidence` merges the fixed partitions and applies the
   unchanged gate functions. `cycle14_accounting --mode all` reads completed jobs,
   including failures, and makes resource/neural/manifest reports. Reporting scripts
   were added after freeze; they contain no fitting or threshold selection.

The main harness uses actual `iter.metta !(main)` with a local scripted transport,
not a paid/live generative model. CPUs4–7 run each trial; loaded trials add two CPU
workers, while research tasks use CPUs0–3. Twelve idle and twelve loaded cells each
include six warm and six fresh-process cases. All ordinary tool deadlines remain
five seconds and finite batch drain240 seconds. Warmup, parser/model startup and
background work are charged. OS cache state is uncontrolled. Pending acknowledgements
never count as useful supported answers.

## Annotation and interpretation

Follow the [annotation guide](cycle-14-annotation-guide.md) to validate the blind
packet or import independently reviewed records into a new private destination.
The graph adapter consumes only the visible dialogue prefix, enforces exact text
versions, preserves unresolved alternatives and reports missing projections in its
denominators. No reviews were obtained here: calibration, selective commitment and
independent graph/query utility remain `BLOCKED_ANNOTATION`.

Fresh role results use54 source groups and a10,000-resample paired bootstrap,
seed14, with Bonferroni family8. Re-DocRED results are exposed regression, not fresh
confirmation. Model scores are not calibrated existence probabilities. Pipeline
invariants and fixture recovery do not establish contextual understanding.

The resource ledger reports observed counters and their gaps. Earlier completed
jobs lack CPU samples; some fault/partial paths lack encoder counters. The original
disk monitor did not retain stderr, so concurrent deletion is a supported mechanism,
not a proven retrospective diagnosis. Preserve these limits when reproducing claims.
