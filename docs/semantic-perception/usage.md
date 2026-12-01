# Semantic perception: setup and contracts

## Offline demonstration

Create the environment using the commands in the repository README. The
checked-in example configuration has no encoders or external services. It
exercises ingestion, extraction, persistence and unknown hypotheses:

```bash
.venv-semantic/bin/python -m perception ingest --config semantic.example.json \
  --conversation demo 'The Jaguar needs maintenance because its engine is overheating.'
.venv-semantic/bin/python -m perception worker --config semantic.example.json --once
.venv-semantic/bin/python -m perception inspect --config semantic.example.json --conversation demo
```

Without an ontology, the output intentionally remains unknown. Without a fitted
calibration artifact, retrieved candidates retain explicit priors rather than
claiming a cosine similarity is a probability.

For live integration, start the persistent worker and set these variables in the
shell running your existing Iter/PeTTa invocation:

```bash
export ITER_SEMANTIC_CONFIG="$PWD/semantic.example.json"
export ITER_CONVERSATION_ID="my-session"
.venv-semantic/bin/python -m perception worker --config "$ITER_SEMANTIC_CONFIG"
```

Run the worker in a separate terminal/process. It does not start Iter itself.
One worker owns each database; ingress can continue in other processes.
`--once` processes at most one queued message. Unset `ITER_SEMANTIC_CONFIG` to
disable capture and context augmentation. Stop the separately started worker
normally when it is no longer needed.

All configuration paths resolve relative to the configuration file. Message
IDs are immutable, and enqueueing an identical envelope twice is idempotent.
Legacy channel strings receive generated IDs and a clearly unspecified source
identity. A connector with richer metadata can use:

```python
from perception.integration import capture

capture("channel-name", original_text, source_id=original_author_id,
        message_id=original_message_id, timestamp=original_timestamp,
        conversation_id=original_conversation_id)
```

## Native model smoke experiment

Install the optional model stack into the separate environment:

```bash
uv pip install --python .venv-semantic/bin/python torch \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-semantic/bin/python -r requirements-semantic-models.txt
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.benchmark --allow-downloads
```

The first run downloads pinned public checkpoints from Hugging Face. Subsequent
runs can omit `--allow-downloads`; neither encoder operation nor import silently
opts into network downloads. Model revisions are in
`experiments/semantic/models.json`. The benchmark saves native vectors,
definition prototypes, timings, split assignments, calibration artifacts,
projections, independently trained pairwise maps and reports under
`.semantic/benchmark/`. It caches vectors using a hash of the corpus, definitions
and encoder configuration. The optional model loader accepts safetensors and
does not execute model repository code.

The benchmark also creates `runtime.json`, `runtime-concepts.json` and a native
ensemble calibration artifact. They are **fixture-only experimental assets**.
Their confidence setting of 0.5 is deliberately explicit metadata, not an
estimate of empirical reliability. The calibration applies only to known aliases
and the exact three model spaces. Arbitrary new mentions remain uncalibrated.

```bash
.venv-semantic/bin/python -m perception ingest \
  --config .semantic/benchmark/runtime.json --conversation example 'Someone mentioned the Jaguar.'
OMP_NUM_THREADS=2 .venv-semantic/bin/python -m perception worker \
  --config .semantic/benchmark/runtime.json --once
.venv-semantic/bin/python -m perception ingest \
  --config .semantic/benchmark/runtime.json --conversation example 'Its engine is overheating.'
OMP_NUM_THREADS=2 .venv-semantic/bin/python -m perception worker \
  --config .semantic/benchmark/runtime.json --once
.venv-semantic/bin/python -m perception inspect \
  --config .semantic/benchmark/runtime.json --conversation example
```

No experiment artifact automatically enables perception in your running agent.

## Module contracts

| Module | Responsibility |
| --- | --- |
| `contracts.py` | Versioned message, context, span, embedding, concept, evidence and hypothesis records; encoder/extractor/reasoner protocols |
| `context.py` | Bounded whole-message context with Unicode character mappings; conservative and optional spaCy extraction |
| `encoders.py` | Native contextual token encoding/pooling and explicitly distinct marked-target HTTP embeddings |
| `alignment.py` | Orthogonal/rectangular/proper-rotation, scaling, ridge, PCA and regularized CCA; affine composition and immutable registry |
| `memory.py` | Multiple prototypes per concept, lexical/vector retrieval, dependence-aware evidence revision and unknown-cluster proposals |
| `calibration.py` | Held-out log-linear calibration with exact encoder-space and candidate-policy checks |
| `pipeline.py` | Incremental async updates and re-encoding earlier mentions in bounded context |
| `scheduling.py` | Operation budgets, monotonic deadlines, cancellation and cached component processes |
| `storage.py` | SQLite inbox, leases, atomic checkpoints and published updates |
| `pln.py` | Explicit truth-value calibration contract and a JSON command adapter for a verified PLN backend |
| `integration.py`, `worker.py` | Optional Iter hooks and the persistent worker |
| `evaluation.py` | Split-leakage checks, prediction/calibration metrics and bootstrap intervals |

`PerceptionPipeline.perceive(message, recent, budget)` is an async generator.
Consumers persist each update, including provisional, suspended and cancelled
results. The worker snapshots evidence state and publishes the update in one
transaction. Expired worker leases can be reclaimed; repeated interruptions
eventually mark a job failed. Finished jobs are not replayed on every model call.

The native adapter encodes the complete bounded context once, pools several
spans, excludes special tokens and rejects incomplete/truncated spans. Supported
configured pooling is mean or first-token; the standalone pooling function also
accepts supplied token weights. First-token pooling is not syntactic head-token
pooling. Input exceeding a configured character or token budget is rejected
explicitly rather than silently losing text.

To use spaCy, install it and a parser model in the worker environment, then set
`"extractor": {"kind": "spacy", "model": "en_core_web_sm"}`. This adapter emits
dependency relationships as reported claims with the original clause and
unresolved negation/modality scope. It does not provide a coreference resolver.

Concept JSON uses the `Concept` record shape. Aliases can collide across concept
IDs; prototypes include space IDs, original observation IDs, domain and optional
transformation provenance. Do not mix vectors from different model revisions or
pooling configurations. The production package contains no Jaguar-specific rules.

## Training and alignment

```bash
.venv-semantic/bin/python -m perception align paired-training-vectors.npz \
  --source-space 'space:SOURCE_HASH' --target-space 'space:TARGET_HASH' \
  --centered --registry .semantic/transformations
.venv-semantic/bin/python -m perception calibrate calibration-examples.json \
  --features lexical score unknown --domain my-evaluation-domain \
  --output .semantic/calibration.json
```

The NPZ contains paired `x` and `y` matrices and is read without pickle. Calibration
examples contain `id`, `label` and `candidates` mapping concept IDs to numeric
feature dictionaries. Include the `__unknown__` hypothesis. When using the
Python fitter, supply training IDs to reject overlap, then set the artifact's
`required_space_ids` and `candidate_policy` to the actual evaluated configuration.
The CLI is for explicitly prepared calibration-only files; it cannot detect
training examples whose provenance you omit.

Configure `transformation_registry` and a list of immutable `transformations`
IDs to enable alignment in the worker. Include target `semantic_spaces` records
in the config, or run the target native encoder first so its exact metadata is
known. Alignment appends a derived view for retrieval and retains the native
vector. Complete affine maps can be composed using `Transformation.then` before
registration. Projections have different target-space IDs and must not be labeled
as rotations. The benchmark's PCA experiment is separate from the generated
runtime's native score-fusion configuration.

## PLN boundary

`pln_bridge` optionally configures `CommandPLNReasoner` with `command` (an argv
list) and `calibration_ids` (accepted conversion artifacts). The process reads
`{schema_version: 1, interpretations: [...], relations: [...], semantics: {...}}`
from stdin and writes `{schema_version: 1, evidence: [...]}` to stdout. Returned
evidence must include likelihood ratios for every active concept including
unknown, confidence, observation IDs, correlation group and calibration ID.

The bridge must preserve provenance and qualifiers and explicitly calibrate the
relationship between PLN truth values and candidate evidence. No automatic
conversion from `(stv strength confidence)` to a normalized posterior is made.
The command runs without a shell and is killed on deadline/cancellation. The
bridge contract is tested; an actual PeTTa/PLN bridge is not supplied or validated
in this checkout.

## Operational limits

The current worker is a local Unix adapter and uses `fcntl` for single-writer
ownership. SQLite, model processes and context serialization are bounded per
operation, while stored history is retained; no production retention or compaction
policy is implemented. Context assembly accepts explicit relevant memories but
the worker currently selects recent same-conversation messages only. The first
agent response may occur before perception completes. Budgeted work returns
partial results; automatic rescheduling of suspended messages and learned
information-gain prioritization remain future work.

## Research cycle 2

The [cycle-2 protocol](cycle-2-protocol.md) specifies contextual evidence,
calibration and alignment experiments. It uses the same pinned models and the
cycle-1 vectors as development/alignment data. Reproduce the new run with:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.research_cycle
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-semantic/bin/python \
  -m experiments.semantic.verify_cycle_worker
```

Model loading is local-only unless `--allow-downloads` is explicitly supplied.
Results, calibration folds, model caches, native prototypes and immutable maps
are written to `.semantic/cycle-2/`. The generated `runtime.json` exercises the
standardized raw-score calibration with the fixed research inventory; it is not
activated automatically. The native worker demonstration uses already evaluated
fixtures to verify integration, not to supply an additional held-out score.

Version-2 calibration records fitted feature means/scales, the unknown prior,
solver convergence, feature schema and exact model/transformation requirements.
Version-1 artifact IDs remain stable. Both the new and legacy fitters accept a
`target` probability distribution instead of a hard `label`, so unresolved known
senses need not be mislabeled as an unknown concept. A calibrated posterior is
still distinct from evidence confidence and source reliability.

```bash
.venv-semantic/bin/python -m perception calibrate calibration-examples.json \
  --features lexical score unknown --domain my-evaluation-domain \
  --standardize --regularization 0.1 --training-ids training-ids.json \
  --output .semantic/calibration-v2.json
```

The research runner chooses regularization using calibration-only expression
folds. The CLI fits the supplied value; it does not select it or certify out-of-
domain calibration. `--feature-schema relative-v1 --standardize` derives relative
score features from candidates; supply the matching feature names. Cycle 2 found
that these richer features could become overconfident, so they are not a default.

Contextual snapshots now replace their predecessor atomically. Their overlapping
observations are not multiplied into an independent-evidence product, and no
intermediate reset to priors is exposed. Contradictions and corrections still
revise the posterior and invalidate dependent conclusions. Separate observations
can accumulate when their observation IDs and correlation groups declare them
independent; the runtime cannot infer real-world independence from text alone.

Connectors can attach `provenance={"repeats_message_id": original_message_id}` to
`capture(...)`; the CLI supports `ingest --repeats-message-id ORIGINAL_ID`. The
replay text must exactly match an available same-conversation source envelope.
The original source text is encoded once, while both message IDs retain valid
offset mappings. Unmarked identical text is preserved, since recurring events
may be legitimate new observations. Paraphrases and syndicated claims need a
separate provenance/deduplication policy. Context limits still apply and can evict
older evidence; this change does not add unbounded episodic recall.

## Cycle 3 research and explicit raw spaces

The [Cycle 3 reproduction guide](cycle-3-reproduction.md) runs pinned 768-wide
models, a frozen SemCor/WordNet manifest, development layer selection, all
dimension/sample-size sweeps, transfer/path/open-set controls, memory diagnostics
and a live source-only query check. It requires the optional research dependencies
and Python 3.11. Large caches and weights remain under `.semantic/cycle-3/`.
No experiment is enabled through ordinary Iter startup.

`TransformerEncoder` accepts explicit `normalization="none"` and a preprocessing
identity for raw native-state experiments. Its defaults remain `"l2"` and
`"unaltered-text-v1"`. A raw-space transformation must match the exact model,
revision, layer, pooling, normalization and preprocessing identity; normalized
legacy embeddings cannot be substituted. Source vectors are preserved and
transformed copies retain canonical observation provenance.

`perception.transfer.TransferMemory` queries a fixed target inventory from one
source embedding and an exact-space registered transform. It exposes the unknown
candidate and never treats the transformed copy as independent evidence.
`TransformationGraph` requires validation of complete simple paths in a named
domain; edge accuracy products are not a routing score. These are experimental
contracts, not automatically selected worker backends.

Cycle 3's array calibration is specific to its complete 1,477-concept inventory
and declared candidate policy. It must not be copied into the existing worker's
default top-eight retrieval policy. The live verification uses the complete
inventory, a matching calibration identity and `WorkingMemory` explicitly.
No calibrated Cycle 3 worker configuration is activated by these experiments.

`WorkingMemory.replace_evidence(..., retract_ids=[...])` can atomically replace
several explicitly superseded clue records. Every supplied ID must already belong
to the same span. Retractions remain in history and dependent beliefs revise
once, without an intermediate prior reset. This does not infer correction scope
or observational independence from natural language.

## Cycle 4 exact representations and evidence packets

The [Cycle 4 reproduction guide](cycle-4-reproduction.md) covers the pinned local
embedding checkpoints, separate representation tracks, fresh corpus, calibration
locks and bounded high-width experiment. Research assets remain under ignored
`.semantic/cycle-4/`. Neither the research commands nor normal startup enable
perception, evidence packets, path routing or concept promotion automatically.

Worker encoder entries can use `kind="local-embedding"`, an explicit local
`path`, and the complete `RepresentationContract` serialized as `contract`.
The contract identifies the checkpoint revision, tokenizer, hidden/output widths,
layer, pooling, projection, normalization, precision, instruction and representation
type. The local asset lock is checked before loading. Native span pooling,
whole-message output and marked-target output have different identities even
when they have the same width. An intermediate Qwen token cannot use later
tokens as evidence; placing a marked target at the end changes the representation.

`packet_mode=true` is an explicit worker option requiring a matching calibrator.
`EvidencePacket` records observation IDs, source, timestamp, likelihood calibration,
correlation/dependency groups, transformation path, qualifiers and retraction links.
`EvidenceLedger` applies corrections atomically, preserves retirement tombstones
across restart and revises dependent hypotheses. Source reliability is separate
metadata; it is not silently multiplied into a posterior. The optional
`QualifierCoreferenceAdapter` proposes competing interpretations using heuristics.
Its output is not calibrated natural-language coreference or correction scope.

The [native worker check](cycle-4-worker-verification.json) uses one Qwen encoder
and a fixed Mixedbread target inventory, with no target query encoder. Its two
concepts and four calibration examples test persistence and wiring only. The
array research calibrators for the 6,578-concept benchmark are separate artifacts
and cannot be substituted into that worker configuration. The
[latency measurements](cycle-4-latency.json) include actual encoder passes and
retrieval; matrix multiplication timing alone is not end-to-end worker latency.

`perception.providers.ProviderAdapter` exposes the documented provider capabilities
for offline, mocked transport tests. Live transmission defaults to disabled and
was not executed in this cycle. Provider aliases, output width, query/document
roles and contextual-chunk boundaries are checked explicitly. These research
adapters do not become active worker encoders merely because an API key exists.
