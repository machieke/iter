# Reproducing Cycle 4

Run from the repository root on `research/semantic-perception`. The frozen
Cycle 3 baseline is `22ad7e194683483b33b6f5c9d53d533df4f4ac30`.
Cycle 4 preregistration was committed at `118baa7`, primary representation
selection at `3e627b4`, and the bounded high-width amendment at `dff5a03`.
The authorized publication destination is the `fork` remote, `machieke/iter`.
The [protocol](cycle-4-protocol.md) records the exact selection procedure,
resource limits, amendments and unchanged research gates.

## Environment and licensed inputs

Use the optional Python 3.11 semantic environment described in the
[Cycle 3 reproduction guide](cycle-3-reproduction.md). Install
`requirements-semantic-research.txt` with an appropriate CPU PyTorch build.
The resource report records actual versions. The executed fresh-checkout checks
reuse this environment and pinned local assets; they are not a clean dependency
reinstall or an independent-machine rerun.

Models are downloaded only by this explicit preparation command:

```bash
.venv-semantic/bin/python -m experiments.semantic.cycle4_prepare \
  --allow-downloads --models 0 1 2 3
```

[cycle4-models.json](../../experiments/semantic/cycle4-models.json) pins revisions,
filenames and available upstream weight hashes. The preparation step hashes
every downloaded file and writes local asset locks. Encoding checks the locks,
uses local files only, and disables remote code. BGE's PyTorch file uses the
restricted `weights_only=True` loader. All inference is float32, without
quantization. The optional API requirements are separate; no live API invocation
is part of this reproduction.

Reuse the checksum-verified SemCor/WordNet archives and frozen Cycle 3 rows under
`.semantic/cycle-3/`. Download the two additional public research archives:

```bash
mkdir -p .semantic/cycle-4/sources
curl -fL 'https://pilehvar.github.io/wic/package/WiC_dataset.zip' \
  -o .semantic/cycle-4/sources/wic
curl -fL 'https://github.com/alvations/pywsd-datasets/releases/download/v0.1.0/raganato-v0.1.0.zip' \
  -o .semantic/cycle-4/sources/wsd.zip
.venv-semantic/bin/python -m experiments.semantic.cycle4_corpus
.venv-semantic/bin/python -m experiments.semantic.cycle4_audit
```

The builder checks all four archive hashes before use. WiC is the authors'
[v1.0 dataset](https://pilehvar.github.io/wic/), licensed CC BY-NC 4.0, by
Mohammad Taher Pilehvar and Jose Camacho-Collados, NAACL 2019. WSD uses the
Raganato unified evaluation package and retains its task citations and original
research terms in `sources/wsd-README`; it has no blanket redistribution license.
SemCor/Brown and WordNet terms remain those recorded for Cycle 3. Raw corpus
text, weights and vector caches remain local and ignored by Git.

The corpus has 108,456 eligible training mentions in the union of three nested
50k samples, 2,400 development and 2,400 calibration mentions. The combined final
collection contains 6,791 mentions, including the strict new-source track's
2,660 SemEval 2013/2015 mentions. The other sources are supplementary. WiC has
2,580 development, 557 calibration and 773 final pairs after exclusions.
The 6,578-entry definition inventory is built from training expressions and
WordNet definitions. Final labels are packaged separately; preparation can read
them to construct deterministic files, but selection/calibration cannot use them.

## Primary extraction and locked selection

The commands below show the dependency order. The recorded execution overlapped
independent encoders on four physical/eight logical CPU cores; thread/batch
settings and measured contention belong to the resource record.

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_extract --model "$model" \
    --phase pilot --threads 2 --batch-size 16
done
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4 select
```

Selection compares 15 native views, independent definitions and training-only
prototypes at both 5k and 25k. It evaluates all eight assignments from the two-view
shortlists. Selected primary views are Qwen layer 21/first, BGE layer 24/first,
and Mixedbread layer 24/last. Preserve and commit the generated
`selection-lock.json` before any final scoring in a new run. The published
[selection lock](cycle-4-selection.json) is the executed record.

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_extract --model "$model" \
    --phase full --threads 2 --batch-size 16
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_extra all --model "$model"
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_legacy extract --model "$model"
done
```

The actual Mixedbread full extraction used one thread. Compact caches preserve
the requested observation IDs and verify completed shards before resumption.
The first Qwen pilot uses the older sparse index layout; the reader handles both
formats. Full caches retain the selected native span and unprompted intended
output. Separate auxiliary caches supply correctly instructed whole-message and
marked-target outputs at 5k, and the WiC task. They are distinct from late chunking.
References use isolated words, a fixed neutral carrier and training-only centroids.
The neutral carrier is **not** matched to each query's original target position.

For the recorded run, set `ITER_CYCLE4_EXTRACTION_DEADLINE` to the actual primary
tier deadline, `2026-12-01T18:16:15+00:00`. A new run must declare its own start and
deadline before work; copying an expired date is not a reproduction resource plan.
Legacy controls use their frozen Cycle 3 layer-1 views. They verify full-forward
versus early-exit parity on real rows before stopping computation at that layer.
MPNet uses its supported eager-attention path.

## Bounded native 2560D attempt

The original Qwen 4B 25k pilot exceeded its throughput forecast. The executed
mitigation retained and checksum-verified completed shards, reduced the predefined
nested sample to 5k, and increased batch size from 16 to 32. The original tier
deadline remained `2026-12-01T18:41:58+00:00`, including interrupted work. This
bounded track cannot stand in for the preregistered 50k high-width comparison.

For a fresh bounded run, omit `--reuse-partial`. To resume the recorded partial
cache, supply its directory containing `extraction-plan.json` and verified shards.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_extract --model 3 --phase pilot \
  --training-size 5000 --threads 2 --batch-size 32 --max-seconds 14400
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_highwidth select
```

Commit the separate high-width selection lock, then extract the bounded full
cache with `--model 3 --phase full --training-size 5000 --calibration-size 512
--bounded-highwidth`. When the selected layer is earlier than the final layer,
this verifies early-exit parity and omits the optional unprompted output/MRL
view from that cache to save compute. Native width and the selected representation stay fixed.
The 512 calibration observations are selected by stable ID hash; all final and
development queries are retained. The other models use 2,400 calibration cases,
so this bounded high-width comparison does not match calibration sample size.
Pass only the remaining
tier seconds as `--max-seconds`; restarting a process does not reset the tier.
Models above 2048 dimensions retain their native width throughout this track.
Qwen 8B/4096D, additional model families and larger high-width sample cells are
explicitly listed as unexecuted/resource-blocked in the package matrix.

After the selected cache completed, a separate final-output attempt used only
the remaining high-width tier. It retained the selected layer-4/first view and
added final-layer last-token pooling. It reused verified pilot observations and
encoded final query contexts without calibration observations. The main 512-case
calibration cache stayed unchanged. Create a separate root and link only the
non-final-label inputs and pinned assets:

```bash
mkdir -p .semantic/cycle-4/high-output
for input in rows.jsonl inventory.json models pilot-3.json highwidth-selection-lock.json; do
  ln -s "../$input" ".semantic/cycle-4/high-output/$input"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_extract --root .semantic/cycle-4/high-output \
  --model 3 --phase full --training-size 5000 --calibration-size 0 \
  --threads 2 --batch-size 64 --max-seconds "$remaining_highwidth_seconds"
```

Compute `remaining_highwidth_seconds` from the declared absolute deadline; do
not restart the four-hour tier. Only on successful completion, copy
`high-output/full-3.json` to `high-final-output.json` in the main root. The scorer
verifies its array checksum and representation contract. These nine unprompted
final-output MRL curves have no open-set calibration and are separate from
correctly instructed query/document output. The attempt report preserves an
initial CLI validation error and the actual retry outcome. Finalize this attempt
before freezing the method manifest and calibration locks.

## Fitting, calibration, sealing and evaluation

Only one process may write `fit-manifest.json` at a time:

```bash
for stage in primary dimensions residuals canonical; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_fit "$stage"
done
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_highwidth fit
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_legacy fit
```

If the high-width full cache completes after the primary residual stage, rebuild
its training references before constructing the final scorer:

```bash
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python - <<'PY'
from experiments.semantic.cycle4_fit import Data, centroid_references
centroid_references(Data('.semantic/cycle-4'))
PY
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_evaluate calibrate
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_auxiliary calibrate
```

Copy and commit **both calibration locks** before the commands below. The primary
evaluator checks the method manifest against its lock before reading final labels.
Hybrid weights and decision thresholds come from development; probability fits
use calibration documents. WiC selection reads only its separate
development/calibration label file. A malformed final-label file is covered by a
test proving calibration does not read it.

```bash
for module in cycle4_evaluate cycle4_auxiliary cycle4_legacy; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic."$module" evaluate
done
for module in cycle4_geometry cycle4_lexical cycle4_gates; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic."$module"
done
```

All six 1024D directions use nested 1k/5k/10k/25k/50k samples and three grouped
seeds. Dimension sweeps use both directions of the preregistered representative
pair and three seeds. Unequal-width maps use rectangular semi-orthogonal
constraints, not invertible rotations. Inference applies the measured float64
affine map followed by float32 cosine scoring; the FP32 benchmark is a separately
checked implementation option. Difference representations apply only the linear
part. Displacement fits use independent same-expression context transitions;
applying them to centroid residuals is an explicitly exploratory functional test.

## Runtime and authored diagnostics

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
    -m experiments.semantic.cycle4_incremental --model "$model"
done
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_registry
.venv-semantic/bin/python -m experiments.semantic.cycle4_runtime ledger
.venv-semantic/bin/python -m experiments.semantic.cycle4_runtime worker
.venv-semantic/bin/python -m experiments.semantic.cycle4_pln \
  --petta /home/purplezky/work/takopi/PeTTa
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_latency
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_performance
```

The existing local PeTTa runtime is invoked, without installing a service. Its
revision, working-tree state, authored program hash and actual PLN.Query outputs
are recorded. The synthetic truth-value conversion is not natural-language truth
calibration. The initial installed checkout was dirty. A second execution from a
clean detached checkout at `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8` reproduced
the exact PLN truth values and corrected candidate posterior. It used the existing
SWI-Prolog installation; no service or new runtime dependency was installed:

```bash
cycle4_petta_dir=$(mktemp -d)
git -C /home/purplezky/work/takopi/PeTTa worktree add --detach \
  "$cycle4_petta_dir" ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8
mkdir -p .semantic/cycle-4/pln-clean
.venv-semantic/bin/python -m experiments.semantic.cycle4_pln \
  --root .semantic/cycle-4/pln-clean --petta "$cycle4_petta_dir"
```

Incremental fixtures have four calibration and four held-out authored
expressions; gold coreference/retractions and the optional automatic adapter are
separate arms. The worker diagnostic configures only a Qwen source encoder and
fixed Mixedbread target prototypes, in a restricted two-concept inventory. It
exercises packet persistence, replay, cancellation and restart. It is not a new
large-inventory quality evaluation. Preserve an existing verification database
before rerunning in a new isolated diagnostic directory.

## Fresh checkout and validation

Run the full test suite from a detached checkout of the intended revision, using
the recorded environment. Link only ignored `.semantic/cycle-3` and
`.semantic/cycle-4` asset directories; keep the source tree clean. Then run:

```bash
/absolute/path/to/.venv-semantic/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=1 /absolute/path/to/.venv-semantic/bin/python \
  -m experiments.semantic.cycle4_verify \
  --root /absolute/path/to/.semantic/cycle-4 \
  --old-root /absolute/path/to/.semantic/cycle-3
ruff check --select F,I,E9 perception experiments/semantic/cycle4*.py \
  tests/test_semantic_cycle4.py
git diff --check
```

The verifier rebuilds the corpus from pinned archives into a temporary directory,
checks exact manifests and label-file hashes, verifies complete representation
cache hashes and reproduces all six selected 50k primary fits within float64
absolute tolerance `1e-8`. The separate FP32 application tolerance is `1e-4`.
It does not rerun every checkpoint forward pass or claim independence from the
cached inputs. Preserve earlier Cycle 1–3 reports and publish only derived,
text-free research artifacts. Push the completed commits to `fork`, then compare
local HEAD with `git ls-remote fork refs/heads/research/semantic-perception` and
the available GitHub branch API.

The recorded bounded Qwen 4B full extraction uses `--threads 2 --batch-size 64`;
its preceding 5k pilot uses batch size 32. The dated protocol amendment records
this batching change before high-width selection and final scoring.

The recorded run also used a process watchdog for the absolute tier deadlines.
Chunk-level checks alone can overshoot while a long shard is in flight. At each
deadline the watchdog stopped only the identified extraction processes still
running, retaining previously completed shards. The deadline-enforcement report
records actual termination, if any; partial caches are not scored as completed
representations. Fitting, calibration, final scoring and documentation continue
without additional encoder inference after these extraction cutoffs.

The bounded high-width maps also have a separate clean-checkout reproduction:
[cycle-4-highwidth-reproduction.json](cycle-4-highwidth-reproduction.json). It
records the executed script, its hash, checkout revision, native 2560D array
checksum and all six 5k bidirectional map errors. Execute the recorded script
from a clean checkout with the same ignored asset links and one BLAS thread.
It reads cached training vectors, does not open final labels, and applies the
same float64 absolute tolerance of `1e-8`. It does not repeat model inference.

The inventory-only causal-context audit is reproducible without final labels:

```bash
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle4_prototypes
```

### Corrected WSD observation identities

The recorded first scoring attempt is invalid because different WSD archives
reuse raw token IDs. Current corpus preparation prefixes observation/context IDs
with the source and rejects duplicates or incomplete labels. Fresh reproduction
uses this corrected builder directly. The recorded run retains existing caches
only through the explicit [ID repair binding](cycle-4-corpus-id-repair.json): text,
spans and integer row positions are unchanged. Do not copy this run-specific
binding into a newly extracted cache. Current cache readers validate either the
fresh input identity or the recorded original identity under that binding.

Original selection/calibration locks remain intact: all non-final inputs, model
methods and auxiliary artifact hashes match those locks exactly. Their original
whole-corpus hashes refer to the pre-repair IDs; the binding connects those hashes
to the corrected corpus. Final scoring is rerun from empty result checkpoints;
invalid results and the old corpus are retained locally under
`.semantic/cycle-4/invalid-id-collision-attempt/`. No extra encoder inference is
needed. Reproduce the corrected corpus and selected fits from a fresh checkout
again using `cycle4_verify` before interpreting final results.
