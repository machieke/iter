# Cycle 8 reproduction

Start with the [protocol](cycle-8-protocol.md), the
[implementation decisions](cycle-8-implementation-decisions.md), and the
[exact cell registry](cycle-8-planned-cells.json). The baseline is
`c709c1172e63880dcce2b735cc937f391515a9ce`. Earlier final populations are exposed
regression data. They are never fresh confirmation or new training labels.

## Required local artifacts

An empty Git clone is insufficient for the cached research. Lawfully acquire the
pinned FEWS archive, Re-DocRED and MultiWOZ 2.2 sources, and the native/extractor
weights. Verify their published checksums and revisions. Reproduce or supply the
verified Cycle 4–7 training caches, spectra, frozen maps and readouts. Raw text,
weights, vectors, SQLite stores and private extraction payloads stay outside Git.

The [source receipt](cycle-8-source-acquisition.json),
[lexical summary](cycle-8-corpus.json),
[Re-DocRED summary](cycle-8-redocred-corpus.json),
[MultiWOZ summary](cycle-8-multiwoz-corpus.json) and
[model contracts](cycle-8-model-view-lock.json) identify the sources. The
[resource report](cycle-8-resource-report.json) records installed dependency
versions. This run reused an existing Python 3.11 environment and pinned local
weights. It does not claim independent downloads or replication.

The actual PeTTa bridge uses revision
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. Pass a local checkout with that exact
revision using `cycle8_relations --petta /absolute/path/to/PeTTa`. The local
default path records this machine's existing checkout; it is not portable.
The actual channel subprocess uses `/usr/bin/python3` and its installed Iter
dependencies, while the semantic worker uses `.venv-semantic/bin/python`.
No hosted model call or paid service is part of this procedure.

## Resource supervision

All fitting, inference, corpus checks and tests run through
`experiments.semantic.cycle8_resources`. Its immutable receipt includes command,
source revision, process identity, start/end timestamps and sampled resource use.
Use a unique job name for each attempted command. Preserve failures and partial
caches. Renewing a lease or resuming a shard must not reset either cumulative
deadline.

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle8_resources \
  --name unique-numerical-attempt --timeout 1800 -- \
  .venv-semantic/bin/python -m experiments.semantic.cycle8_numerical numerical
```

Add `--inference` for every new neural forward. The six-hour neural window
includes pilots, retries and verification, with a ten-minute verification
reserve. The numerical window is eight hours. Registered process trees share
a 32 GiB RSS ceiling, new Cycle 8 artifacts a 30 GiB ceiling, and the filesystem
must retain 30 GiB free. A sampling gap over five seconds or stale lease stops
work. The [failure census](cycle-8-failure-census.json) preserves the observed
supervisor loss and explicit retries; an unobserved monitoring gap is not claimed
as verified compliance. Numerical work uses one BLAS thread. Native extraction
uses three threads for Qwen and four for BGE/Mixedbread; relation extraction and
direct latency use two, and the lifecycle worker uses four. Timings include shared-host
contention and do not measure physical DRAM traffic or isolated hardware capacity.

The committed deadlines describe this completed run. They are not reusable
authorization to rerun an exposed final experiment. A new research run requires
a separately documented resource admission and fresh preregistered population.

## Dependency order

1. Reproduce the 200-test baseline and selected cached fits. Package fresh FEWS
   with `cycle8_corpus` and independent corpora with `cycle8_aux_corpus`. Packaging
   alone reads source annotations; final annotations are then sealed with mode
   000. Verify all corpus hashes. Keep `.semantic/cycle-8/spectra` and
   `conditioning-development.json` as read-only references to the frozen Cycle 7
   artifacts. Candidate and observation model directories also reuse exact
   pinned assets, with new inference results stored separately.
2. Commit protocol and cell identities before fitting. Run `cycle8_metric` and
   `cycle8_student` under numerical guards. Student admission uses the first
   complete fixed-budget learned fit to forecast the remaining grid; no partial
   student counts as a completed cell. Keep all seeds, full versus sampled losses,
   supervision access and unavailable exact paired populations explicit.
3. Run `cycle8_extract pilot --model M`, then admitted `full --model M`, for
   M=0/1/2. All 7,744 lexical query/prototype inputs use the exact native contracts.
   The neural queue serializes expensive forwards. `cycle8_dialogue conservative`
   and `parser --pilot`/`parser` produce fresh task-slot observations. For relations,
   use `cycle8_observations ARM pilot` then admitted `ARM full` for parser, coref,
   unconstrained and constrained arms; conservative extraction needs no learned
   forward. The six extraction arms share source inputs and fixed automatic
   occurrence/pair caps. Oracle annotations are evaluation controls only.
4. Run `cycle8_evaluate selection`, `cycle8_calibration selection`,
   `cycle8_width selection`, `cycle8_router selection`,
   `cycle8_benchmark benchmark`, `cycle8_dialogue selection` and
   `cycle8_active selection`. Power planning (`cycle8_benchmark power`) precedes
   any final scoring. Selected geometry, models, losses, thresholds and budgets
   use training/calibration/development only. The exact numerical dependency
   sequence is in `cycle8_selection_queue.py`.
5. After relation outputs are complete, run `cycle8_relations selection` with
   pinned PeTTa. Run `cycle8_live` under an inference guard for cache-disabled
   direct teacher/student/native/router query latency. Startup and offline index
   costs are separate. Run `cycle8_runtime --output ...` under an inference guard
   for actual worker/channel lifecycle verification. `cycle8_numerical numerical`
   checks strict FP32 parity; `cycle8_numerical memory` demonstrates persistent
   symbolic identities. `cycle8_pln_regression` verifies actual cyclic/withdrawal
   mechanics with its required `--petta` path, separate from natural relation quality.
6. Run `cycle8_audit` while final files remain inaccessible. Prepare the separate
   `cycle8_highwidth` admission/resume plan. No 8B forward is part of Cycle 8:
   checkpoint tests use small arrays and preserve the previously failing Qwen
   padding screen. Higher-width execution and paid compute remain explicit
   omissions, not partially completed fits.

Each command above is a guarded child command unless it only prepares metadata.
Queue code shows the exact attempts and prerequisites. Failed receipts are
immutable: a corrected attempt gets a new name and an explanation.

## Commit-bound label release

This run committed the exact global locks as
`e98400be2c73c0bceed96ac20f5c7c955e83873a` at 2026-12-03 14:17:51 UTC.
Only afterward did the release step make the three final annotation files
readable. Their checksums and the release revision are preserved in the
[validation receipt](cycle-8-validation.json).

All three final files must still have mode 000 when freezing. The global locks
bind every selection/calibration, fitted registry and array, exact native cache,
development/calibration scores, corpus input, automatic observation and episodic
snapshot. The separate expected final-label hashes come from packaging summaries.

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle8_lock freeze
git add docs/semantic-perception/cycle-8-selection-lock.json \
  docs/semantic-perception/cycle-8-calibration-lock.json \
  docs/semantic-perception/cycle-8-evidence-file-lock.json
git commit -m "Lock Cycle 8 selections and evidence before final labels"
.venv-semantic/bin/python -m experiments.semantic.cycle8_lock verify
.venv-semantic/bin/python -m experiments.semantic.cycle8_lock release
.venv-semantic/bin/python -m experiments.semantic.cycle8_final_queue
```

`cycle8_final_queue` guards each final stage within the original numerical
deadline. It never fits or reselects methods using final labels. Final costs are
measured only for already frozen policies. Oracle width choices use final labels
solely as an explicitly unattainable upper reference.

The recorded run's first `final-relations` attempt stopped when a NumPy boolean
could not be serialized in the report. Its receipt, logs and twelve-cell partial
report remain preserved. The output-type repair was committed as
`fbcc321e410fa3476e836deed538b34bb299a6cf` and retried under the unique name
`final-relations-retry-1`, with identical locked selections and evidence and
validated existing PLN caches. The remaining final stages resumed directly;
the initial label-release receipt and cumulative budgets were not reset.
That retry completed all 24 graph diagnostics, then found a second reporting
error when successful extraction records contained `error: null`. The separate
`final-extraction-retry-1` attempt resumes only the extraction summary with
`cycle8_relations extraction --final`; the graph diagnostics are not rerun.
See the [recovery receipt](cycle-8-final-evaluation-recovery.json) for checksum
and retained-cell comparisons.

## Fresh-checkout verification

Create a detached worktree at the recorded tested source revision. In it create
real ignored `.semantic/` and `.venv-semantic/` directories, then symlink their
children to the verified artifact roots and existing environment. Do not replace
the entire directories with symlinks: trailing-slash ignore rules distinguish
them. Run `cycle8_validation` from this clean checkout with an absolute shared
Cycle 8 output root. It supervises the full test suite, nine selected metric
refits, three selected student refits, twelve frozen baseline refits and all
three corpus reconstructions. Every original fitted artifact is checksum-checked.

The [validation receipt](cycle-8-validation.json) gives the actual tested revision,
test count and exact commands. [Cached refits](cycle-8-cached-refits.json) compare
fresh numerical fits to saved arrays at tolerance 1e-8;
[corpus reconstruction](cycle-8-corpus-reconstruction.json) compares exact
manifest/input/sealed-label hashes. These checks reuse stored training vectors
and source archives. [Fresh inference](cycle-8-student-live-cost.json) instead
executes new query and prototype forwards with result caches disabled; native
vector tolerance remains 1e-4. The worker/channel and PLN receipts separately
verify actual integration, cancellation, restart, replay, withdrawal and
preservation of the original response as semantic evidence remains untrusted.

## Publication

After all jobs finish, run `cycle8_publish resources`, `validate`, and `cells`.
Generate the scientific figures with `cycle8_figures`, review them, and complete
the results and package matrix. Run `cycle8_publish manifest` last, followed by
`cycle8_publish verify` and `git diff --check`. The manifest excludes itself and
private data, and binds all public Cycle 8 artifacts and implementation files.
Earlier reports and production defaults must remain byte-identical.

Commit results separately from protocol, implementation and global locks. Push
without force only to `fork/research/semantic-perception` (`machieke/iter`). Compare
local HEAD, `git ls-remote fork refs/heads/research/semantic-perception`, and the
GitHub API branch SHA. Remote verification happens after the final commit; no
self-referential commit hash is fabricated inside that commit's artifacts.
