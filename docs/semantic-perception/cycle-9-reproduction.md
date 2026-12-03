# Cycle 9 reproduction

This opt-in experiment creates and queries actual PeTTa atoms. It does not enable
semantic perception by default, call an LLM/API, promote an ontology, or merge
into master. Full semantic quality evaluation is blocked by missing independent
contextual annotations. Existing human Re-DocRED entity/relation labels support
only the narrower component diagnostics.

## Runtime and data

Use branch `research/semantic-perception`; the frozen baseline is
`c2967b19936703990921ece8641523efa64b96fa`. PeTTa must be a **clean** checkout at
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. The actual Iter MeTTa receipt also uses
`patham9/petta_lib_easypy` at `acf15c3fac8aaac573cb9cb1b570313fde5fd9a9`.
The report's package matrix records the reused `.venv-semantic` and system
Python/SWI environments. Set `ITER_PETTA_RUNTIME` for the runtime tests when the
checkout is elsewhere. The pipeline needs spaCy and `en_core_web_sm`; the optional
local encoder additionally needs torch, transformers and the locked BGE-M3 assets.

The runtime commands in this run were supervised with:

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle8_resources \
  --root .semantic/cycle-9 --name UNIQUE_JOB --timeout 1200 -- COMMAND
```

Add `--inference` for any neural job. The reused supervisor has a legacy
`CYCLE8_RESOURCE_LEASE` environment name; its file points to the **Cycle 9** job.
The absolute numerical and neural deadlines in `cycle-9-resource-plan.json` are
immutable. Reproduction after they expire requires a separately admitted resource
root and deadlines; never extend/reset this run's limits. `--verification` in the
neural driver uses one development document plus controls, without output caches.
Each output directory and job name is immutable; retries use new names.

Raw source, final labels, weights, vector arrays, journals containing licensed
text and large receipts stay in ignored `.semantic/`. The public data lock lists
all selected IDs and hashes. The source archives are the original Re-DocRED
`train/dev/test_revised.json` files pinned by that lock. The corpus builder reads
those locally acquired source archives, restores their mode 000, excludes earlier
exposed documents and contexts, and writes a new sealed final-label file. It does
not fetch or transmit private data.

```sh
mkdir -p .semantic/cycle-9-rebuild
.venv-semantic/bin/python -m experiments.semantic.cycle9_corpus \
  --root .semantic/cycle-9-rebuild
```

This packaging command needs the prior Cycle 3–8 exposure manifests/context
caches to reproduce the exclusion audit. Compare corpus, final-label and manifest
SHA-256 with `cycle-9-data-lock.json`. Do not replace missing historical exposure
files with an empty exclusion list.

## Actual AtomSpace, channel and agent checks

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle9_scenarios \
  --root .semantic/cycle-9/scenarios-NEW --runtime /path/to/pinned/PeTTa
.venv-semantic/bin/python -m experiments.semantic.cycle9_agent \
  --root .semantic/cycle-9/agent-NEW --runtime /path/to/pinned/PeTTa \
  --dependency /path/to/pinned/petta_lib_easypy
```

Run those commands under the supervisor. The agent harness imports actual
`utils.metta` and invokes its `receive_channel` / `invoke_tool` functions. It does
not call Iter's unconditional `main` or initialize its external LLM client.
The original channel text is checked against the SQLite ingress record; the
existing channel wrapper's `[fixture] ` prefix is also checked. Three worker
invocations with a two-stage budget resume at stages 1, 3 and 4, then actual tool
claims are compared with the same native process's query results. The trace
includes actual PLN selection/derivation output.

For an explicitly configured local research session, start the owner:

```sh
.venv-semantic/bin/python -m perception.atom_service \
  --runtime /path/to/pinned/PeTTa --directory /private/state/atoms \
  --socket /private/state/atoms.sock
```

Use a JSON configuration like:

```json
{
  "schema_version": 1,
  "database": "queue.sqlite3",
  "atom_socket": "/private/state/atoms.sock",
  "budget_seconds": 30,
  "max_operations": 2,
  "atomspace": {"policy": "priority", "feedback": true, "max_stage": 4}
}
```

Set `ITER_SEMANTIC_CONFIG` to that file only for the intended process. The existing
capture hook queues the original text. Run `python -m perception worker --config
/path/config.json --once` repeatedly or start its persistent loop. The optional
encoder configuration under `atomspace.encoder` takes absolute `path`, `output`
and `resource_root` values and requires the admitted resource supervisor.
`tools/semantic_atoms.py` exposes `status`, `claims`, `paths`, `history`, safe
structural `query`, and `pln`. Its payload is JSON. The `paths` action performs an
actual three-relation scoped join. Tool results are attributed claims, not verified
world facts. With no opt-in configuration, the service is unused and tools return
a disabled response.

## Locked component and neural evaluation

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle9_evaluate \
  --split development --output .semantic/cycle-9/component-development-NEW
.venv-semantic/bin/python -m experiments.semantic.cycle9_neural \
  --split development --output .semantic/cycle-9/neural-development-NEW
```

Commit the implementation, data, encoder and selection/calibration locks before
running either final command. The component driver checks this before reading
final labels and restores their sealed file mode after loading. Final text never
contains gold spans, IDs or relationships in automatic arms. Gold-span,
gold-referent, gold-relation and gold-atom interventions run in separate stores.
The primary component scoring uses sets of exact spans and directed relation
triples, preserving roles and permissible referent renaming via exact annotated
mentions. Duplicate atoms earn no additional recall. Gold-atom path questions
are generated from human relations and are explicitly not independently reviewed
question-answer gold.

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle9_evaluate \
  --split final --output .semantic/cycle-9/component-final-NEW
.venv-semantic/bin/python -m experiments.semantic.cycle9_neural \
  --split final --output .semantic/cycle-9/neural-final-NEW
```

All 64 final documents enter the automatic/native graph arms and oracle controls;
the first 16 in frozen hash order enter neural cost comparisons. Whole-message,
fixed-window, isolated syntactic and contextual syntactic/hierarchical spans use
the same pinned encoder. Isolated batch size 8 controls the batch-size-1 cost
comparison. F/G reuse exact E views with zero *additional* forwards; their
standalone representation cost is reported. The parser does not use vector
scores to select relationships. Native cosine can propose uncalibrated type
candidates from prior active observations under an exact ViewContract match.

Secondary boundary controls are input sentences and a fixed contextual-word
cosine threshold 0.5, maximum 12 words per span, first 96 words, punctuation/newline
breaks. These are frozen without final-label tuning. Report their coverage/cost
and sample-size limits separately from the A–G primary contrasts.

Fresh checkout validation repeats the full suite, actual channel/PLN receipt,
corpus hash reconstruction and cache-disabled neural controls using the same
pinned environment and weights. Reused environment/model assets are disclosed;
no claim of rebuilding the operating system or redownloading weights is made.

The original implementation/selection lock remains intact. The compatibility
amendment records one post-evaluation, behavior-equivalent syntax repair to
`atom_service.py`: nested context managers replace formatting unsupported by
Iter's actual Python 3.8.10 interpreter. Fresh agent execution caught this issue;
the worker/encoder use Python 3.11. The added system-interpreter regression check
and renewed complete fresh suite cover the repair. No semantic algorithm, model,
final-data selection or acceptance threshold changed.
