# Cycle 10 reproduction

Cycle 10 is opt-in. The frozen implementation and every relevant source/fitted
artifact hash are in `cycle-10-selection.json`; the baseline is `81598b89…`.
Use the pinned PeTTa and Python bridge revisions in the architecture audit.
Python 3.11 in `.venv-semantic` runs research/worker code; the actual agent's
tool subprocesses also import the bridge under system Python 3.8. The package
matrix records the reused environment. No paid or hosted model calls are needed.

## Resource supervision and private assets

The original absolute neural/numerical windows in `cycle-10-resource-plan.json`
must never be extended or reset. Reproduction after expiration requires a new
admission in an isolated checkout with its own `.semantic/cycle-10` resource
root, while preserving the original run. Reuse verified weights and prior source
archives through explicit local paths; do not silently substitute new revisions.
Most drivers intentionally use `.semantic/cycle-10` as their cohort/resource root.
The initial source archives and final labels are sealed mode 000 outside Git.

Run substantive commands under the supervisor:

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle8_resources \
  --root .semantic/cycle-10 --name UNIQUE_NAME --timeout 1200 -- COMMAND
```

Add `--inference` for every neural command. The legacy `CYCLE8_RESOURCE_LEASE`
environment variable points to the new Cycle 10 job lease. New output directories
and job names must be unique; failed attempts are never overwritten. The model
adapter enforces the absolute deadline and ten-minute verification reserve.
The resource scope is all registered process trees, not a whole-host profiler.

Rebuild the corpus in a precreated directory:

```sh
mkdir -p .semantic/cycle-10/rebuilt-corpus
.venv-semantic/bin/python -m experiments.semantic.cycle10_corpus \
  --root .semantic/cycle-10/rebuilt-corpus
```

Compare all three corpus/final-label/manifest hashes with the data lock. Keep the
Cycle 1–9 exclusion inputs present. The corpus builder uses the previously pinned
Re-DocRED archives and never downloads replacement text. Raw text, labels,
weights, model arrays and journals containing licensed text remain outside Git.

## Implementation and actual loop

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle10_agent \
  --root .semantic/cycle-10/main-NEW
.venv-semantic/bin/python -m experiments.semantic.cycle10_scenarios \
  --root .semantic/cycle-10/scenarios-NEW
.venv-semantic/bin/python -m experiments.semantic.cycle10_reasoning \
  --output .semantic/cycle-10/reasoning-NEW
```

The main-loop harness starts a loopback mock OpenAI-compatible transport and
executes the real `iter.metta` entrypoint. It runs 18 ordinary main/model/tool
cycles, three bounded worker dispatches per message, native queries and three
local channel sends. Alice's ownership correction changes the scoped join;
Bob's later message does not retract Alice. The AtomSpace owner restarts and
reproduces the exact native state. Model decisions and response text are scripted;
the receipt is not a live generative-quality evaluation. `ITER_MAX_CYCLES=18`
allows normal completion; zero/unset preserves the persistent main loop.

`cycle10_restart` separately restarts the actual main process from a copy of the
saved main-loop experience and native journal. The published restart receipt
loads 28 saved experience messages, runs two main cycles with native queries and
exits normally with unchanged semantic state. It preserves the original run.

For a local opt-in runtime, start `python -m perception.atom_service` as described
in the Cycle 9 guide. Use a configuration such as:

```json
{
  "schema_version": 1,
  "database": "queue.sqlite3",
  "atom_socket": "/private/state/atoms.sock",
  "worker_python": "/absolute/path/to/.venv-semantic/bin/python",
  "budget_seconds": 20,
  "max_operations": 2,
  "context_output_chars": 3500,
  "atomspace": {
    "cycle10": true,
    "policy": "graph",
    "selection": "ranked",
    "span_budget": 64,
    "feedback": true
  }
}
```

Set `ITER_SEMANTIC_CONFIG` and `ITER_CONVERSATION_ID` only in the intended process.
The existing semantic transformation includes bounded native active claims.
`semantic_atoms` supports `claims`, `paths`, `evidence`, `attention`, `history`,
safe `query`, `pln` and `refine`. Refinement dispatches the configured local worker;
a cold neural load can exceed the main tool deadline, so use a background worker
for neural configurations. A channel can expose trusted `perception_metadata()`
for source/message/context IDs and timestamp while retaining its normal string
return. Undeclared senders cannot authorize cross-turn links or corrections.

Optional `atomspace.encoder` accepts the pinned BGE path, immutable output path
and admitted resource root. Add `relation_scorer` and `relation_manifest` to use
the optional shared-context relation encoder. The manifest contains the exact
encoder contract, scorer SHA-256 and `feature_width: 398`. Relation candidates
retain UNKNOWN alternatives and are never inserted as independent fact support.
The neural-check receipt includes an executable example of this attachment.

## Component experiments

Run training and development before selection. These commands illustrate the
original fixed paths; use a new checkout/root when reproducing existing outputs.

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle10_encode \
  --split train --output .semantic/cycle-10/neural-train
.venv-semantic/bin/python -m experiments.semantic.cycle10_encode \
  --split development --output .semantic/cycle-10/neural-development
.venv-semantic/bin/python -m experiments.semantic.cycle10_relations --train \
  --cache .semantic/cycle-10/neural-train --output .semantic/cycle-10/relation-fits
.venv-semantic/bin/python -m experiments.semantic.cycle10_alignment --fit \
  --pairs 1000 --cache .semantic/cycle-10/neural-train \
  --output .semantic/cycle-10/alignment-1000
```

The original two-document pilot was reused for two training documents only;
the encoder receipt separately counts reused and new forwards. Admit `--pairs
5000` only after a measured 1k resource forecast and at least 5,000 exact pairs.
The original 5k admission records 7,825 available atom and 26,852 relation pairs.
No smaller substitute is labelled 1k/5k. Source and target contracts must match
their own registered encoders exactly; old layer-12 maps cannot be substituted.

Commit implementation/data/encoder/selection/calibration locks before final
labels. `cycle10_common.cohort` checks frozen code, corpus and sealed label hashes.
The final cohort is 48 documents; cost comparison uses the first 16 in frozen
order. Final commands are:

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle10_encode \
  --split final --output .semantic/cycle-10/neural-final
.venv-semantic/bin/python -m experiments.semantic.cycle10_graphs \
  --split final --selection ranked --output .semantic/cycle-10/graph-final
.venv-semantic/bin/python -m experiments.semantic.cycle10_graphs --chunks \
  --split final --output .semantic/cycle-10/chunk-final
.venv-semantic/bin/python -m experiments.semantic.cycle10_coreference \
  --split final --output .semantic/cycle-10/coreference-final
.venv-semantic/bin/python -m experiments.semantic.cycle10_relations \
  --split final --cache .semantic/cycle-10/neural-final \
  --output .semantic/cycle-10/relations-final
.venv-semantic/bin/python -m experiments.semantic.cycle10_alignment \
  --split final --cache .semantic/cycle-10/neural-final \
  --fits .semantic/cycle-10/alignment-5000 \
  --output .semantic/cycle-10/alignment-final-5000
.venv-semantic/bin/python -m experiments.semantic.cycle10_neural_checks \
  --split final --cache .semantic/cycle-10/neural-final \
  --output .semantic/cycle-10/neural-cost-final
```

Also evaluate the 1k fit, retaining all shuffled/random/identity controls. Counts
distinguish gold endpoints, automatic endpoints, bounded candidate omissions and
unmatched predictions. Unannotated relations are not negative training labels;
reported precision is annotation-relative. Cluster metrics explicitly use the
gold mention universe with missing mentions as singletons; end-to-end pair
metrics preserve missed endpoints. Generated gold-atom path queries are not
independently reviewed downstream question-answer gold.

The post-final `cycle10_annotation_audit` is a separately labeled sensitivity
analysis: repeated occurrence/entity annotation entries are deduplicated and one
source with overlapping exact-span entity membership is excluded from partition
metrics and unique-mention transfer. It never replaces frozen primary metrics
or changes fits/thresholds. See `cycle-10-annotation-audit.json` for its criteria
and denominators; raw annotation entries are not all independent mentions.

## Fresh validation and publication

Use a fresh detached checkout for the full suite, main-loop receipt, scenario
replay/rebuild, corpus reconstruction, selected fits and `--verification`
cache-disabled neural checks. The original validation reused local environment,
runtime and weights; it did not rebuild the OS or redownload models. Compare
fresh array/score drift, not file timestamp bytes, for numerical refits. Check
the package matrix, full job/cell/failure/resource registries and private artifact
hash manifest. Source text and credentials must not enter publication artifacts.

Push without force only to verified `fork/research/semantic-perception`, then
compare full local HEAD, remote Git ref and GitHub API SHA and check a clean tree.
The final publication receipt is generated after the report commit, avoiding a
self-referential tracked commit hash.
