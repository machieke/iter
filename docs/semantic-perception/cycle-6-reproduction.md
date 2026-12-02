# Cycle 6 reproduction

Run from the repository root on `research/semantic-perception`. The frozen
baseline is `28fe0ddfb2cce6b263ccdfc20a3811ecd14719dd`. Experimental backends,
candidate calibration and anytime scheduling remain opt-in. The
[protocol](cycle-6-protocol.md) specifies the populations, gates and resource
limits; [results](cycle-6-results.md) and the [package matrix](cycle-6-package-matrix.md)
separate measured behavior from missing evidence.

## Environment and inputs

Use Python 3.11 and the recorded semantic environment, with
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and
`TOKENIZERS_PARALLELISM=false`. The optional environment is not a new mandatory
application dependency. Local inference needs the recorded CPU PyTorch,
Transformers, NumPy, SentencePiece and safetensors packages; parser observations
also need spaCy 3.8.7 and the pinned `en_core_web_sm` 3.8.0 assets. Do not silently
replace tokenizer/model revisions. Exact contracts and asset digests are in the
[candidate inventory](cycle-6-model-inventory.json),
[native views](cycle-6-native-models.json) and [parser lock](cycle-6-parser-lock.json).
The baseline [environment receipt](cycle-6-environment.json) predates the parser
installation; the final validation receipt records the resulting environment.

Raw data, weights, vector/score caches, journals and checkpoints stay under the
ignored `.semantic/` directory. They are intentionally absent from Git. Reuse
requires verifying all exact input and asset hashes; reused dependencies or
weights do not constitute an independent download.

| Source | Pinned input | Prepared receipt |
|---|---|---|
| FEWS | [Publisher archive](https://nlp.cs.washington.edu/fews/fews.zip), SHA-256 `fed1f65f458cb58b9fae8107b50eee349146a911f1322b4cba74c47c52aebc08` | [WSD corpus](cycle-6-corpus.json) |
| WiC-TSV English | [Revision `7bddf326add99eb40a2b85a331deffafead2a73f`](https://github.com/semantic-web-company/wic-tsv/tree/7bddf326add99eb40a2b85a331deffafead2a73f), English data CC BY 4.0 | [Auxiliary corpus](cycle-6-wic-corpus.json) |
| Schema-Guided Dialogue | [Revision `e852981ae34990f4358979625854259302feaa78`](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78), CC BY-SA 4.0 | [Dialogue corpus](cycle-6-sgd-corpus.json) |

FEWS is repackaged into disjoint expression/source groups; these are not the
publisher's leaderboard splits. WiC-TSV's labeled development set is the named
auxiliary holdout, because official test labels are unavailable. SGD's state
changes are correction proxies in crowd-worker paraphrases of simulated tasks.
FEWS code licensing alone does not establish a license for every underlying
quotation. This repository publishes hashes, identifiers and aggregate metrics,
not raw quotations or definitions.

Place publisher source trees under `.semantic/cycle-6/sources/` as expected by
`cycle6_corpus` and `cycle6_aux_corpus`. Keep the prior Cycle 3–5 input manifests
and raw prepared contexts available for overlap exclusion. The new 1024D maps
reuse the exact verified Cycle 5 training representations, with nested seed-0
5k/10k pools and only development-authorized 50k expansion. No compressed
surrogate replaces a native-width fit.

## Bounded execution order

The original neural tier was one absolute six-hour window beginning
2026-12-02 10:10:43 UTC; it cannot be resumed by resetting its clock. A later
independent rerun needs a separately declared resource allocation and output
directory. It must not be presented as continuing the original bounded run.
Every guarded job name is immutable; use an explicit attempt suffix after a
failure. The supervisor records aggregate experiment RSS/disk, its maximum
sampling gap, the subprocess exit and raw log hashes.

The original commands use `.venv-semantic/bin/python`. A representative guarded
command is:

```bash
OPENBLAS_NUM_THREADS=1 .venv-semantic/bin/python \
  -m experiments.semantic.cycle6_resources \
  --name UNIQUE_JOB --inference --timeout 21600 -- \
  .venv-semantic/bin/python -m experiments.semantic.cycle6_extract \
  --kind candidates --model 0 --template meaning --phase selection
```

Omit `--inference` for CPU-only fitting, metrics, PLN and tests. Do not overlap
neural jobs. Primary forwards use at most four threads, and Qwen uses three.
The regular inference lease ends ten minutes before the absolute tier deadline;
only the explicit fresh-checkout verification path can use that reserve.

1. Reproduce the baseline tests and cached fits at the frozen revision. Those
   receipts establish regression integrity, not fresh neural encoding.
2. Package FEWS with `python -m experiments.semantic.cycle6_corpus` and the
   auxiliary sources with `python -m experiments.semantic.cycle6_aux_corpus`.
   Immediately make the three final annotation files mode `000`. Validate
   source-prefixed IDs, exact bounds, split groups and checksum coverage. Run
   `cycle6_audit leakage` before opening final annotations.
3. Extract both candidate templates on nonfinal inputs, then run
   `cycle6_select_candidates`. Complete only the selected final template for
   each model. Extract the three exact native views with `cycle6_extract
   --kind native --model N --phase full`. All final annotations remain sealed.
4. Run `cycle6_alignment fit`, `cycle6_primary features` and
   `cycle6_primary selection`; then `cycle6_alignment selection`.
   Expand only directions whose recorded 10k-minus-5k development MRR is at
   least `.01`, using `fit(root, (50000,), directions)`, and repeat alignment
   selection without discarding earlier pilot/control results.
5. Run `cycle6_dialogue conservative`, `cycle6_dialogue parser`,
   `cycle6_aux_scores infer` and `cycle6_aux_scores diagnostics`. Parser and
   candidate inference require the same neural lease. Run CPU-only
   `cycle6_dialogue selection`, `cycle6_aux_scores selection`,
   `cycle6_shortlist selection` and `cycle6_anytime selection`.
6. Run `cycle6_pln_quality selection --petta PINNED_CLEAN_PETTA` using PeTTa
   revision `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. Preserve the original
   rejected dirty-runtime attempt and the superseded calibration-label attempt.
   Repeat the actual worker regression via `cycle5_bridge verify` in a new
   Cycle 6 output directory, and run `cycle6_pln_regression` for cyclic rules,
   repeated stamps, independent/conflicting supports and complete withdrawal.
7. Verify small fresh forwards and the actual worker/channel from a clean
   checkout before optional global reranking. Run `cycle6_global_rerank plan`;
   execute only complete cells admitted by its measured forecast, with
   `cycle6_global_rerank infer --model N`. This is global top-K reranking,
   not exhaustive scoring over every dictionary definition.
8. Run `cycle6_lock freeze`, commit the exact selection/calibration locks and
   referenced selections, then run `cycle6_lock release`. Release verifies
   committed bytes and all bound hashes before making final annotations
   readable. Every final evaluator repeats lock and label-integrity checks.
9. Run the `final` stage of `cycle6_primary`, `cycle6_alignment`,
   `cycle6_shortlist`, `cycle6_dialogue`, `cycle6_aux_scores`,
   `cycle6_pln_quality`, `cycle6_anytime` and `cycle6_global_rerank`.
   Run `cycle6_components` for the fixed natural extractor subset. These stages
   consume cached model outputs; actual PLN queries remain separate measured
   CPU work. No final result may change a threshold, template, map or population.
10. Run fresh-checkout tests/refits/corpus reconstruction, record validation,
    and reconcile all cells with `cycle6_publish`. Inspect the report and
    `git diff --check`, commit, push `fork research/semantic-perception`
    without force, and compare local, remote Git and GitHub API SHAs.

The modules accept `--root` where shown by `--help`; some fixed Cycle 6
orchestration paths deliberately refer to the preregistered root. The full
[resource report](cycle-6-resource-report.json) records the exact executed
commands and attempts. The source acquisition helper itself is not required:
publisher archives/revisions and cryptographic hashes define the input contract.

## Clean-checkout verification

Create a detached worktree at the committed implementation. Its `.semantic/`
must be a real ignored directory; place symlinks to the verified Cycle 3–6 asset
directories inside it. Use the existing environment by absolute Python path.
This verifies committed source while explicitly reusing dependencies, model
weights, raw source archives and selected caches.

```bash
python -m pytest -q
python -m experiments.semantic.cycle6_reproduce inference --output RECEIPT.json
python -m experiments.semantic.cycle6_runtime --output NEW_ISOLATED_DIRECTORY
python -m experiments.semantic.cycle6_reproduce fits --output RECEIPT.json
python -m experiments.semantic.cycle6_reproduce corpus --output RECEIPT.json
```

Wrap each substantial command in `cycle6_resources`; the first two neural
verification commands need `--inference` and a live original-tier lease.
The inference check makes new model calls on 16 development candidate pairs per
selected scorer and four development queries/four definitions per native view.
It compares fresh outputs to the original cache at absolute tolerance `1e-4`.
That batch-size verification tolerance is distinct from the `1e-6` posterior
precision eligibility criterion used for FP32 versus FP64 arithmetic.

The refit check verifies all map/cache hashes and refits the six selected maps
from cached training vectors at tolerance `1e-8`. The corpus check rebuilds FEWS
from the pinned archive and requires exact row, inventory, label and manifest
hashes; run it only after selection is frozen and final annotations released.
The worker fixture uses development examples assembled into an authored lifecycle
sequence, not a held-out natural correction experiment. It verifies actual
candidate calls, SQLite state, repeat/restart behavior, original channel return
and publication of semantic context as untrusted data. Twelve actual budget
probes complement the separately labeled cached anytime replay.

The [repair history](cycle-6-repairs.json), [failure census](cycle-6-failure-census.json)
and [cell registry](cycle-6-planned-cells.json) preserve unsuccessful and missing
work. `COMPLETED` in the registry means a cell was measured; it does not mean its
research gate passed.

The final full suite ran at `119acb08b3f4e3aef9d238ef593fc1669d8bcea8`.
Subsequent source changes are publication accounting, aggregate plotting and an
import-order cleanup whose normalized AST matches the tested production file.
The [validation receipt](cycle-6-validation-receipt.json) records these exact
revisions and the clean-checkout compile check. Generate the standalone PNG,
SVG and PDF comparisons from committed aggregate metrics with:

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.semantic.cycle6_figures
```

Plot rendering does not fit models, select results or read raw labels. The
optional global inference cell may continue after lock release concurrently
with CPU final evaluation; its admitted model/template/K/input list remain
fixed, and its inference loader never opens final labels.
