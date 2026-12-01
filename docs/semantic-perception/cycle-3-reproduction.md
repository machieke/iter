# Reproducing Cycle 3

Run from the repository root on `research/semantic-perception`. The reviewed
baseline is `17e4fae`; preregistration is `9f4081b`; the representation selection
was committed at `e0c61c2` before final evaluation. The bounded authentic
context-window supplement was specified at `364f57f` before its execution.
The user's authorized publication remote is `fork` (`machieke/iter`).

## Environment and inputs

Use Python 3.11 and the optional semantic environment. Exact installed versions
and CPU/RAM/GPU status are in [the environment record](cycle-3-environment.json).
The run used CPU torch 2.15.0+cpu, transformers 4.57.3, tokenizers 0.22.2,
NumPy 2.4.6 and NLTK 3.9.2. PyTorch installation is platform-specific; the
fresh-checkout check reused this installed environment rather than reinstalling
every dependency or claiming independence from this machine.

```bash
uv venv --python 3.11 .venv-semantic
uv pip install --python .venv-semantic/bin/python -r requirements-semantic-research.txt
uv pip install --python .venv-semantic/bin/python 'torch==2.15.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
.venv-semantic/bin/python -m experiments.semantic.cycle3_prepare --allow-downloads
.venv-semantic/bin/python -m experiments.semantic.cycle3_corpus --download
```

The preparation command fetches only pinned public files, verifies each SHA256,
and loads safetensors without remote executable code. The exact model revisions,
tokenizer/config/weight hashes and filenames are in
[cycle3-models.json](../../experiments/semantic/cycle3-models.json). All models
have native hidden width 768 and 12 transformer layers:

| Checkpoint and pinned model card | License and training lineage |
| --- | --- |
| [BERT-base](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/README.md) | Apache-2.0; pretrained BERT weights |
| [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/blob/e2da8e2f811d1448a5b465c236feacd80ffbac7b/README.md) | MIT; separately pretrained RoBERTa, sharing BERT's architectural ancestry and some text sources |
| [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md) | Apache-2.0; sentence-pair fine-tune of microsoft/mpnet-base, not independent of that parent |

MPNet token pooling and its intended final-layer sentence mean are separate
representations. Earlier BERT Tiny/ALBERT/RoBERTa fixtures remain historical
controls through the Cycle 2 reproduction; they are not fresh held-out evidence.

The corpus command downloads NLTK's
[SemCor package](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/semcor.xml)
and WordNet archives and checks hard-coded archive hashes. SemCor's distributed
README/Princeton license and WordNet's notices are retained under local
`sources/`. NLTK's underlying
[Brown package metadata](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.xml)
specifies noncommercial use; that restriction is distinct from the permissive
WordNet annotation/database terms. This cycle uses the corpus locally for
research and publishes no raw text or derived text dataset. The committed
compressed manifest contains observation IDs, offsets, labels, groups and hashes.
WordNet definitions are independent prototypes, not copied query examples.

| Source archive | SHA256 |
| --- | --- |
| semcor.zip | 126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655 |
| wordnet.zip | cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59 |

## Commands

```bash
.venv-semantic/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.research_cycle --output .semantic/cycle-2 --threads 2
```

The initial 59 tests passed. Reproduced Cycle 2 metrics differ only by floating-
point rounding below 1e-12; see [the comparison](cycle-3-baseline-reproduction.json).
Prior committed reports are unchanged.

```bash
for model in 0 1 2; do
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 .venv-semantic/bin/python \
    -m experiments.semantic.cycle3_extract --model "$model"
done
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3 select
```

Extraction resumes from verified complete shards and refuses silent truncation.
It extracts layers 1/3/6/9/12, each with mean and first-token pooling, plus final
sentence mean. Native arrays remain float32; fitting uses float64. Peak extraction
RSS and actual timings are recorded per model. The first run encoded 23,074
contexts/prototypes per model without span/length failures.

Selection considers only the 1k training pilot and development data. Commit the
generated `selection-lock.json` before the next command in a new research cycle;
this cycle's committed lock is [cycle-3-selection.json](cycle-3-selection.json).
Do not silently reselect against final scores.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3 evaluate
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_diagnostics
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_verify
OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_figures
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_audit
```

The sweep fits all six directions at seven dimensions, five nested training sizes
and three grouped seeds. Full width is 768 with no PCA. Reduced widths have
independent training-only PCA on each model. `report-base.json` checkpoints the
completed fits, controls and paths; `cycle3 summarize` can rerun calibration and
report generation from that checkpoint without refitting. All attempted
configurations and training-group counts appear in the report.

Diagnostics use the same frozen 240-query subset for preprocessing/window
comparisons, and historical Cycle 2 prefixes for memory checks. The live
verification loads only BERT as a query encoder, retrieves against stored
RoBERTa prototypes, preserves the native vector, checks checkpoint/replay
invariance and validates graph selection against measured complete paths.
No target query encoder or PeTTa/PLN runtime is invoked in that transfer path.

The explicitly exploratory supplements are separate commands, run after their
protocol amendments. They do not change the primary model/layer selection:

```bash
OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_lexical
OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_projection_controls
OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.cycle3_leakage_sensitivity
```

`cycle3_audit` adds absolute document/expression bootstrap intervals and complete
held-out paired-query geometry, then verifies every array checksum. Absolute
intervals use the shared paired estimator with a zero reference; its `difference`
field is therefore the absolute metric estimate. Those oracle geometry scores
are never passed to transfer inference. The surface-exposure audit and filtered
refit prevent the primary target-level holdout from being mislabeled as zero
lexical exposure.

```bash
uvx --from ruff ruff check --isolated --select F,I,E9 \
  perception experiments/semantic/cycle3*.py tests/test_semantic_transfer.py
.venv-semantic/bin/python -m pytest -q
git diff --check
```

## Artifacts and limits

Large arrays, weights, scored-query caches, raw corpus text and serialized full
matrices remain under ignored `.semantic/cycle-3/`. The public report includes
hashes, exact spaces, transform IDs, ranks, selection decisions and aggregate
metrics. The archive-backed manifest was independently rebuilt from the pinned
sources with identical hashes. The fresh-checkout check uses a `git archive`
export and the recorded Python environment, so untracked source files cannot
make tests pass accidentally. It does not rerun every model forward pass on an
independent host.

SemCor includes only one source collection; pretraining overlap is unknown.
Document grouping does not turn multiple mentions into independent documents.
Held-out expression/concept subtracks are much smaller than the main track.
The selection and calibration scopes, supplemental omissions and research gates
are detailed in [the package matrix](cycle-3-package-matrix.md).

The baseline comparison, local and fresh-checkout tests, linter/compile checks,
manifest rebuild, live transfer verification and artifact checks are recorded in
[cycle-3-validation.json](cycle-3-validation.json). Research runs reused pinned
cached weights; a full dependency reinstall and a complete forward-pass rerun on
a second machine were not performed.
