# Reproducing Cycle 5

Run from the repository root on `research/semantic-perception`. The frozen
baseline is `84d73bacec7b3dff5584234b49eefdfb165ae321`; protocol commit `ecb9a7e`
precedes selection and final evaluation. The authorized publication remote is
`fork`, mapped to `machieke/iter`. Earlier cycles, the invalid Cycle 4 scoring
attempt, and the repaired Cycle 5 development objective remain preserved.

The [protocol](cycle-5-protocol.md) specifies all gates and resource ceilings.
The [selection lock](cycle-5-selection-lock.json) and
[calibration lock](cycle-5-calibration-lock.json) must be committed exactly before
the final evaluator will open labels. Natural dialogue has its own earlier
[parser/calibration lock](cycle-5-dialogue-selection-lock.json).

## Environment and inputs

Use the optional Python 3.11 CPU environment from the
[Cycle 4 reproduction guide](cycle-4-reproduction.md), including the pinned local
model, SemCor and WordNet assets. The executed receipts reuse installed
dependencies and checksum-verified caches. They do not claim a clean dependency
installation, an independent machine, or independent re-encoding of all vectors.

`experiments/semantic/cycle4-models.json` pins model revisions, dimensions,
licenses and upstream asset checksums. Every used local file has a verified
asset lock; remote model code is disabled. The new 8B assets were prepared with:

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle4_prepare \
  --root .semantic/cycle-5 --models 4 --allow-downloads
```

The high-width scheduler creates a reference under the old model lookup directory
only if that location is absent; it does not replace old weights. Model 4 is
Qwen3-Embedding-8B revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, output
width 4096. Qwen 0.6B/4B/8B belong to one related model family. Trained MRL output
claims never apply to arbitrary hidden-state truncation.

Obtain the publisher's five-round MASC sentence archive (53 word/POS sets):

```bash
mkdir -p .semantic/cycle-5/sources
curl -fL 'https://github.com/nancyide/anc-website/releases/download/datasets-2026-09-25/masc_wordsense.zip' \
  -o .semantic/cycle-5/sources/masc_wordsense.zip
.venv-semantic/bin/python -m experiments.semantic.cycle5_corpus
```

The builder enforces SHA-256
`ccce5d4468a799531cacb3968b0e07db025dd3fb52d354d556856b27ddc0d732`.
MASC is distributed under [CC BY 3.0 US by its publisher](https://anc.org/data/masc/downloads/data-download/).
Retain the original attribution and WordNet terms. The corpus preserves exact
source offsets and standoff annotation sets, excludes source-identity collisions,
and rejects unmapped WordNet 3.1 keys instead of calling them unknown senses.
Raw text, weights and vectors stay outside Git. The public manifest contains
identities and hashes, not a replacement redistribution of raw data.

For natural dialogue, fetch the exact paths/URLs and verify the SHA-256 values in
[the MultiWOZ source manifest](cycle-5-multiwoz-source-manifest.json) under
`.semantic/cycle-5/sources/multiwoz/`. The source is
[`budzianowski/multiwoz` at `fe0c8e65cfcd8462bd33c86e35f21addc84ca82b`](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b),
under its MIT repository terms. Keep official train/dev/test dialogue splits.

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle5_dialogue --phase prepare
.venv-semantic/bin/python -m experiments.semantic.cycle5_dialogue --phase lock
# Commit the exact generated dialogue lock before evaluating.
.venv-semantic/bin/python -m experiments.semantic.cycle5_dialogue --phase evaluate
```

## Bounded inference and selection

The historical tier files are immutable execution receipts: primary inference
ran under the six-hour deadline from 2026-12-01 21:36:41 UTC; high-width inference
under the two-hour deadline from 22:13:28 UTC. A resumed historical run does not
reset those clocks. A separately declared replication must use its own isolated
artifact root, preregistration and tier start/deadline files before any forward
pass. Never overwrite the published locks or source manifests to reopen an old
final dataset as fresh evidence.

The dependency order in the executed run was:

```bash
# With the absolute tier receipts already recorded:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_resources
# Run the monitor in its own terminal; independent model jobs may overlap
# only within the aggregate memory/CPU/storage budget.
```

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_visibility --model "$model"
done
# Adaptive BGE extension was declared after its initial visibility failures:
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_native_sweep --model 1
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_extract --model "$model" --phase selection
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_encoder_diagnostics --model "$model"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_extract --model "$model" --phase full
done
```

The historical run overlapped these jobs. BGE layer-12 early exit was enabled
only after a real exact-parity check; Qwen used 1–3 threads after thread-count
parity. Chunk receipts record settings. Exact occurrence, role, carrier, model
contract and input hashes bind each cache. Completed shard checksums are verified
on load. Partial exact sizes remain incomplete; no truncated replacement is
silently treated as the requested experiment.

The final primary extraction stopped at 03:22:46 UTC, before the unchanged
03:36:41 deadline. At the 03:19 forecast, the earliest remaining exact sample
needed 269 saved chunks: about 1,693 seconds even using the fastest observed
chunk, against 1,060 seconds left. The fixed extraction order and partial caches
were preserved. This was an empirical resource forecast, not a mathematical
speed bound or a decision based on final scores. The
[stop receipt](cycle-5-primary-stop-forecast.json) records the inputs and stopped
processes. An explicit [final fit pass](cycle-5-final-fit.json) then checked every
available exact sample, including those without a completed-union marker.

The initial BGE development selection used an incorrect global sense average.
Its artifact is retained in
[the invalid-attempt record](cycle-5-selection-invalid-objective-1.json).
The correction restored the preregistered nested expression/sense objective
before final labels were opened; [repair receipt](cycle-5-selection-objective-repair.json).
Corrected selection still chose native layer 12/first.

The high-width commands used final-token and marked-context screens only,
sequential model loading, and the unchanged two-hour deadline:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_visibility --model 3 --batch-size 4 \
  --modes final-token marked-context
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_highwidth --model 4
```

## Fits, locks and final scoring

Each model's calibration requires completed definition and calibration/development
vectors. Experience locks require the exact 5k seed-0 training pool; completion
of other seeds is not a prerequisite. The final compute order prioritizes seed 0
at 1k/5k/10k/25k/50k, followed by the remaining three-seed unions at those sizes.
The protocol records this compute-order amendment before final WSD scoring.
The scheduler
`cycle5_finish_inputs` waits for these prerequisites and fits completed sizes;
it never opens final labels or reduces the requested sample size.

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_calibrate --model "$model"
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_prototypes --model "$model"
done
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python -m experiments.semantic.cycle5_fit
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_controls --phase fit
.venv-semantic/bin/python -m experiments.semantic.cycle5_evaluate --phase lock
# Commit the two generated public locks exactly before the next commands.
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_evaluate --phase native --model "$model"
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle5_evaluate --phase prototypes --model "$model"
done
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_evaluate --phase transfer
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_evaluate --phase factorial
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_evaluate --phase experiential_transfer
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_controls --phase evaluate
```

The first final native report hit a JSON serialization error for a NumPy false
in a sparse subgroup. The [preserved failure and repair](cycle-5-final-serialization-repair.json)
changes only that flag's Python type; recomputed score/rank array hashes are
unchanged. The [post-lock change audit](cycle-5-post-lock-change-audit.json)
records unchanged locks and critical selection/data/fitting/evaluation files,
and identifies the reporting and compute-only timing additions.

`cycle5_latency` must run within the primary deadline; it records neutral document
carriers for `cycle5_residual` as well as native/readout, cache and IPC timings.
`cycle5_controls --phase performance` checks development precision and matrix
batch timings. The final controls report also measures warm direct, precomposed
and sequential two-hop application at batches 1/16/256 on cached calibration
vectors, plus one-time affine composition. This post-lock timing extension does
not select routes or change the semantic comparisons; encoding, map loading and
retrieval are excluded, and concurrent local workload is disclosed.
The residual diagnostic is reused authored development evidence,
not fresh WSD confirmation. `cycle5_ledger` and `cycle5_journal` measure the five
requested packet scales. Journal verification requires a fresh local database.

## Actual runtime and fresh-checkout validation

Use a clean detached PeTTa checkout at
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. The path must be safe as a fixed MeTTa
library atom. Incoming message content is never inserted as executable syntax.

```bash
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_pln --petta /path/to/clean-petta
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_bridge verify --petta /path/to/clean-petta
# Neural worker fixture also requires remaining primary inference time:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle5_runtime
```

The bridge verification is an authored assumption fixture with a separately fit
authored conversion, not automatic natural-language truth calibration. It uses
the real command bridge and persistent worker. The retained-state PLN fixture
separately verifies transitive stamped withdrawal and re-inference. The channel
fixture must live beneath a `channels` directory to exercise the actual ingress
hook. The initially misplaced fixture and parser repair are recorded, not hidden.

From a clean detached repository checkout, reference the existing `.semantic`
assets and installed semantic Python environment explicitly. Then run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /path/to/semantic/python -m pytest -q
ruff check --select F,I,E9 perception experiments/semantic/cycle5*.py tests/test_semantic*
OPENBLAS_NUM_THREADS=1 /path/to/semantic/python \
  -m experiments.semantic.cycle5_reproduce \
  --output /path/to/local/receipt.json
```

Reproduction rebuilds MASC packaging from the pinned raw archive, compares rows,
inventory, compressed manifest, label and conflict-file hashes, checks all
completed selected/native vector shards, and refits the largest completed seed-0
map for each direction in float64 (tolerance 1e-8). It explicitly reports any
missing direction. Exact locks and final label coverage are checked before
scoring. Run PeTTa/worker verification in another fresh artifact root to avoid
overwriting an existing SQLite verification database.

After all inference has stopped, create `.semantic/cycle-5/stop-resource-monitor`
and retain sampled resource receipts. `cycle5_publish` generates the numeric
audits, cell census, static SVG figures, results and package matrix. It requires
completed native and experience evaluations. The validation receipt records
which checkout and dependency/cache reuse were actually tested. Commit reports,
push `fork research/semantic-perception` without force, and compare local HEAD,
`git ls-remote fork` and GitHub's branch API SHA. No deployment, API spending,
autonomous grounding or ontology promotion is part of this procedure.
