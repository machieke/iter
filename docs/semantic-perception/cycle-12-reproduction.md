# Cycle 12 reproduction

Baseline: `bdf450bccc3195ab92f897ba63ddc821fe6a6927`. The selection lock pins
implementation/dependency hashes before final release. Runtime PeTTa:
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`; easypy:
`acf15c3fac8aaac573cb9cb1b570313fde5fd9a9`. Research/worker Python is 3.11.14;
main-loop tools also execute under system Python 3.8.10. The existing pinned
virtual environment and assets are reused, not independently reinstalled.

Every substantive command uses this supervisor (add `--inference` for models):

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle8_resources \
  --root .semantic/cycle-12 --name UNIQUE_NAME --timeout 1200 -- COMMAND
```

Keep immutable job names/output directories. The original absolute neural deadline
is 2026-12-11 19:01:02.348706 UTC; numerical deadline is 23:01:02.348706 UTC.
Do not reset them. Later reproduction needs a separate admitted resource root.
Limits: 16 GiB aggregate registered RSS, 6 GiB new root artifacts, 20 GiB minimum
free disk, 5-second maximum monitor gap, two model CPU threads, no paid calls,
600-second verification reserve. Shared-host timings include external contention.
Editing, metadata reads, hashes and publication commands are outside child-job scope.

Pinned Re-DocRED sources remain in `.semantic/cycle-8/new-sources/re-docred`;
UP English EWT in `.semantic/cycle-11/sources/up-english`, revision
`b955f2aa8295834fcd0256c131de641116a8443a`. Data locks record upstream licensing,
archive/blob hashes, source grouping, exclusions and duplicate quarantine. UP gold
is projected dependency heads, not full-span gold. Source disjointness does not
establish absence from model pretraining. Raw licensed text/labels, private
journals, model weights and large arrays stay outside Git.

Reconstruct and verify both corpora (six corpus/label/manifest hashes):

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle12_corpus --root NEW_CORPUS
.venv-semantic/bin/python -m experiments.semantic.cycle11_verify --kind corpus \
  --original .semantic/cycle-12 --fresh NEW_CORPUS --output NEW_RECEIPT.json
```

The verifier is deliberately reused unchanged. Final label files remain mode 000
except during checksum-checked gated reads from a clean committed implementation.
Development commands below use `--split development`; final uses `--split final`.
The final registration run adds `--native`. Automatic model assets are local-only.

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle12_registration --split development --output NEW_REGISTRATION
.venv-semantic/bin/python -m experiments.semantic.cycle12_encode --split train --output NEW_TRAIN
.venv-semantic/bin/python -m experiments.semantic.cycle12_relations --train --cache NEW_TRAIN --output NEW_FITS
.venv-semantic/bin/python -m experiments.semantic.cycle12_encode --split development --output NEW_CACHE
.venv-semantic/bin/python -m experiments.semantic.cycle12_learned --split development --output NEW_LEARNED
.venv-semantic/bin/python -m experiments.semantic.cycle12_identity --split development --cache NEW_CACHE --learned NEW_LEARNED --output NEW_IDENTITY
.venv-semantic/bin/python -m experiments.semantic.cycle12_relations --split development --cache NEW_CACHE --fits NEW_FITS --output NEW_RELATIONS
.venv-semantic/bin/python -m experiments.semantic.cycle12_roles --split development --output NEW_ROLES
.venv-semantic/bin/python -m experiments.semantic.cycle12_neural_checks --split development --cache NEW_CACHE --limit 2 --output NEW_CONTROLS
```

Training used v1 automatic candidate metadata; only unchanged gold-pair features
fed the scorer. v3 fixes automatic non-overlap and shared-64 ranking before final.
The final cost cell uses first 24 final documents, `--limit 24 --verification`,
cache-disabled source forwards, matched isolated/batch-8 pools, fixed contextual
scorer, exact original ContextEncoder comparison and split lazy pooling. Do not
interpret it as separately retrained isolated quality. No new transfer-map search.

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle12_scenarios --root NEW_SCENARIOS
.venv-semantic/bin/python -m experiments.semantic.cycle12_growth --output NEW_GROWTH
.venv-semantic/bin/python -m experiments.semantic.cycle12_agent --root NEW_MAIN
.venv-semantic/bin/python -m experiments.semantic.cycle11_restart --source NEW_MAIN --output NEW_RESTART
```

Main/restart use the actual Iter main loop with deterministic local transport;
there is no live generative quality claim. `cycle12_scenarios` changes only the
seed set for authored prior controls; native execution is real. Fresh recomputation
excludes Delta hashes and measured OPERATION_COST telemetry; journal restart checks
all atoms. Growth vectors are explicitly synthetic allocation controls.

For frozen-checkout verification, create a detached Git worktree at the selection
commit and link the existing private `.semantic` and `.venv-semantic` roots. Keep
that checkout clean. Run tests/main/restart/scenarios, corpus reconstruction,
`cycle12_relations --train` from the saved training cache, then
`cycle11_verify --kind fits` to compare every array. Fresh inference runs separately
from cached refits. Reusing the environment is disclosed, not an independent install.

Opt-in worker configuration uses `atomspace.cycle12: true`,
`selection: high-recall`, `span_budget: 512`, `identity_policy: lexical`,
`antecedent_limit: 16`, `relation_policy: ranked`. `max_operations` controls each
refinement dispatch. First dispatch registers only. `semantic_atoms` exposes
`occurrences` and occurrence-targeted `refine`, plus existing frames/claims/PLN.
Check the actual agent receipt for the complete executable configuration.
