# Cycle 7 reproduction

The protocol is [cycle-7-protocol.md](cycle-7-protocol.md); implementation details and pre-final repairs are in [cycle-7-implementation-decisions.md](cycle-7-implementation-decisions.md). Raw FEWS/SGD text, model weights, paired vector caches and local observation records remain outside Git. Public manifests contain derived metadata and checksums. Reproduction requires the lawfully acquired pinned source archives and the prior Cycle 4–6 artifacts; an empty clone alone cannot reproduce cached fits.

## Runtime and source identities

Use the exact published source revision and the package versions in `cycle-7-environment.json`. Native controls use the existing Python 3.11 semantic environment and Transformers 4.57.3. Only the independent 4096D checkpoint screen uses Transformers 5.3.0 from `.semantic/cycle-7/runtime5`, through an explicit `PYTHONPATH`. The actual Iter channel subprocess uses `/usr/bin/python3` with its existing dependencies; it makes no hosted model call. PeTTa is pinned to `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`.

The fixed model IDs, revisions, dimensions, pooling and source/license audits are in [cycle-7-model-inventory.json](cycle-7-model-inventory.json). Source archive hashes and split membership are in [cycle-7-data-manifest.json](cycle-7-data-manifest.json), [cycle-7-corpus.json](cycle-7-corpus.json) and [cycle-7-sgd-corpus.json](cycle-7-sgd-corpus.json). Artifact manifests verify public report bytes; local registries verify fitted-array hashes. This is reuse of verified archives, weights and environments, not an independent download.

## Guarded execution

Run all fitting and inference through `experiments.semantic.cycle7_resources`. Its immutable receipts record the command, start/end timestamps, revision, process identity, status and sampled resource use. A job name cannot be reused. Renewed runs must use a distinct name under the same absolute tier deadline. Do not delete the tier files or reset a deadline to complete an interrupted cell.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv-semantic/bin/python -m experiments.semantic.cycle7_resources \
  --name example-unique-job --timeout 14400 -- \
  .venv-semantic/bin/python -m experiments.semantic.cycle7_alignment selected
```

For new neural forwards add `--inference` before `--timeout`. The neural tier is six hours, including retries and verification, with ten minutes reserved for verification. The numerical tier is eight hours. Limits are 32 GiB aggregate registered process-tree RSS, 30 GiB new Cycle 7 artifacts and at least 30 GiB free disk. A stale or unhealthy resource lease fails closed. CPU thread counts and concurrent work affect timing; the recorded timings are shared-machine measurements.

## Dependency order

1. Reproduce the frozen baseline tests and cached fits. Package fresh FEWS with `cycle7_corpus` and SGD with `cycle7_aux_corpus`; these write final annotation files with mode 000. Verify the public corpus hashes and run `cycle7_audit leakage` before any release.
2. With the verified Cycle 5 training caches, run `cycle7_spectra`, `cycle7_spectral_uncertainty`, `cycle7_alignment grid`, `cycle7_learned alignment`, `cycle7_learned readouts`, `cycle7_controls maps`, `cycle7_controls native`, `cycle7_controls probes` and `cycle7_joint fit`. Keep all three seeds. Ineligible BGE/Mixedbread target-token MRL cells remain unavailable.
3. Run `cycle7_extract --kind native --model M --phase full` for M=0/1/2. Candidate scorer 0 uses `--template meaning`; scorer 1 uses `--template json`. Run each candidate's `--phase selection` before `--phase full`, so development timing excludes final batches. Every command uses its own guard and job name. Existing exact prototype vectors may be reused only when representation and input identities match.
4. Generate observation packets with `cycle7_dialogue conservative` and `cycle7_dialogue parser`, then fit `cycle7_dialogue selection`, `cycle7_pln_quality selection --petta /absolute/path/to/pinned/PeTTa` and `cycle7_relational selection`. Run pinned `cycle7_observations coref pilot`, `coref full`, `generative pilot`, `generative full`; then `cycle7_active selection`. The selected extractor is determined from development quality/cost. `cycle7_live` measures eight development dispatches and fresh selected-extractor calls.
5. `cycle7_selection_queue` shows the exact numerical dependency order: conditioning development and selected fits; map selection and 50k admission; admitted fits and repeated map selection; joint selection; width selection; numerical diagnostics; primary features, selection/calibration and anytime selection. It waits for successful prerequisite job receipts. Individual CLI entry points permit a distinct, audited retry after a failed job.
6. With `PYTHONPATH=.semantic/cycle-7/runtime5:.`, run `cycle7_highwidth screen qwen`, `screen nemotron`, `pilot qwen`, `pilot nemotron`, each guarded as inference. Screens use matched, length-eligible inputs. Both pilot calls share a single immutable joint admission forecast. Run `cycle7_publish highwidth` to publish the complete receipts and explicit omissions.
7. Freeze all selections and calibrations while the final annotation files are still inaccessible. Commit both public global lock files and implementation. Only then verify and release:

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle7_lock freeze
git add docs/semantic-perception/cycle-7-selection-lock.json \
  docs/semantic-perception/cycle-7-calibration-lock.json \
  docs/semantic-perception/cycle-7-evidence-file-lock.json
git commit -m "Lock Cycle 7 selection and calibration before final evaluation"
.venv-semantic/bin/python -m experiments.semantic.cycle7_lock verify
.venv-semantic/bin/python -m experiments.semantic.cycle7_lock release
.venv-semantic/bin/python -m experiments.semantic.cycle7_final_queue \
  --petta /absolute/path/to/pinned/PeTTa
```

The locks bind all fitted registries, selections, calibration parameters and feature/data identities. Every final loader verifies committed locks and exact annotation-key coverage. Final labels must not trigger reselection. Authored high-width screens, previous-cycle probes and task-slot annotations retain their explicitly limited evidential roles.

For this run, the global-lock commit is `9bd50e106163277a86c746fa875977d5284f3dab` (09:07:57 UTC, 2026-12-03); final labels were released at 09:09:50 UTC. All ten final jobs completed from that source revision without retries or selection changes. The final source change after scoring only clarifies figure labels and strips generated SVG trailing whitespace; no metric or gate implementation changed.

## Clean-checkout verification

Create a detached worktree at the tested revision. Create real `.semantic/` and `.venv-semantic/` directories there, then symlink their children to the verified cycle directories and existing environment files. The trailing-slash ignore rules do not ignore a symlink replacing the whole directory: the first setup attempt exposed this and was rejected before verification; its failed receipt is retained. Run from the clean worktree, with output paths under the ignored Cycle 7 artifact root. Each verification command gets a distinct guarded job name:

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle7_reproduce fits \
  --output .semantic/cycle-7/fresh-refits.json
.venv-semantic/bin/python -m experiments.semantic.cycle7_reproduce corpus \
  --output .semantic/cycle-7/fresh-corpus.json
.venv-semantic/bin/python -m experiments.semantic.cycle7_reproduce inference \
  --output .semantic/cycle-7/fresh-inference.json
.venv-semantic/bin/python -m experiments.semantic.cycle7_runtime \
  --output .semantic/cycle-7/fresh-runtime
.venv-semantic/bin/python -m pytest -q
```

These are child commands: wrap `fits`, `corpus` and tests with numerical guards, and `inference`/`runtime` with neural guards. They cannot run outside an active supervisor lease. Cached refits rebuild selected maps from stored training vectors; they are not new encodings. The inference check disables candidate result caching and performs new native and candidate forwards against the pinned weights. Corpus verification repackages the original FEWS archive deterministically. Actual worker/channel verification exercises persistence, withdrawal, repeated inputs, restart, deadline budgets and preservation of the original channel response. The final receipts identify the exact tested checkout; subsequent report-only commits do not imply that another source revision was tested.

The completed verification receipts are:

| Verification | Tested revision | Result |
|---|---|---|
| Frozen baseline | `fd586540db4ab8368505c69cf7ac09ecb18fe09d` | 188 tests; six cached refits with zero drift |
| Deterministic corpus reconstruction | `6423463b2ccbf76d6995a24d12e6bbf07d44be7f` | Four identical FEWS file hashes |
| Fresh selected/baseline cached refits | `6ca868cad6ea7e1c317eeaf84d46d49a7b4483fd` | 12 exact refits; 777 fitted-array hashes; complete native/candidate cache checks |
| Fresh inference | `9bd50e106163277a86c746fa875977d5284f3dab` | 14 new forwards, 56 inputs; errors within 1e−4 |
| Actual worker/channel | `9bd50e106163277a86c746fa875977d5284f3dab` | Original response preserved, zero replay drift, clean cancellation |
| Complete suite | `9bd50e106163277a86c746fa875977d5284f3dab` | 200 passed in 93.99 seconds |

Relevant corpus/fit code did not change between its verification revision and the global lock. Verification reused pinned local weights, source archives and the installed environment. A fresh checkout is not a fresh dependency download. The exact executed commands, revisions, deadlines and log/sample hashes for all 80 registered attempts are in [cycle-7-resource-report.json](cycle-7-resource-report.json); package versions are in [cycle-7-environment.json](cycle-7-environment.json).

## Reporting and publication

After all registered jobs finish, run `cycle7_publish reconcile`, then `cycle7_figures`. Review the generated PNG/SVG/PDF, complete the results and package matrix, and run `cycle7_publish manifest` last. Check every manifest hash, `git diff --check`, the frozen prior-cycle paths and a clean source tree. Commit the final reports separately from the pre-final locks.

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle7_publish reconcile
.venv-semantic/bin/python -m experiments.semantic.cycle7_figures
.venv-semantic/bin/python -m experiments.semantic.cycle7_lock verify
.venv-semantic/bin/python -m experiments.semantic.cycle7_publish manifest
git diff --check
```

Do not rerun fitting or calibration against these exposed final labels. A new research cycle requires a separately preregistered population and fresh locks. Re-running final scoring for mechanical reproduction must preserve existing outputs and record any runtime-dependent cost differences.

Push without force to `fork`, branch `research/semantic-perception`. Compare `git rev-parse HEAD`, `git ls-remote fork refs/heads/research/semantic-perception` and the GitHub API branch SHA. API equality is checked after the commit and is not fabricated as a self-referential hash inside it.

The [publication audit](cycle-7-publication-audit.json) independently compares all 446 baseline tracked files. Only README research links change; every prior-cycle and production file remains byte-identical. It also checks all preregistered IDs, unique final records, closed jobs, job log/sample hashes, strict JSON, lint/format and figure rendering. The complete suite and fresh inference remain attributed to the actual locked revision tested.
