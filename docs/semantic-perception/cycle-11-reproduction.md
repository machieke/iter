# Cycle 11 reproduction

Use the frozen baseline, runtime and bridge revisions in the
[architecture audit](cycle-11-architecture-audit.md), and the source/fitted hashes
in [selection](cycle-11-selection.json). Python 3.11 in `.venv-semantic` runs
research and workers; actual main-loop tools also run under system Python 3.8.
The recorded environment is reused, not independently reinstalled.

## Resources and data

The original absolute neural deadline is 2026-12-11 16:24:49.920196 UTC and the
numerical deadline is 20:24:49.920196 UTC. Never reset them. Reproduction after
expiration requires a new admission in an isolated checkout with its own resource
root, preserving these artifacts. Keep verified existing weights and archives.
Registered process trees share 16 GiB RSS, 6 GiB new artifacts, at least 20 GiB
free disk, monitoring gaps at most five seconds and two inference threads.

Every substantive command runs under:

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle8_resources \
  --root .semantic/cycle-11 --name UNIQUE_NAME --timeout 1200 -- COMMAND
```

Add `--inference` for neural execution. Job names and output directories are
immutable. The legacy `CYCLE8_RESOURCE_LEASE` identifies the new root's lease.
Metadata, hashing and publication checks are disclosed separately from supervised
child work. Timings are from a shared CPU host.

`cycle11_corpus --root NEW_DIRECTORY` reconstructs both cohorts. Compare the six
corpus/label/manifest hashes with `cycle11_verify --kind corpus`. It reuses pinned
Re-DocRED sources and the UP source archive, with prior-cycle exclusions intact.
Final labels stay mode 000 except during checksum-checked gated reads.

UP English EWT is pinned to commit `b955f2aa8295834fcd0256c131de641116a8443a`.
Its [English conversion notes](https://github.com/UniversalPropositions/UP-1.0/blob/b955f2aa8295834fcd0256c131de641116a8443a/UP_English-EWT/README.org)
describe PropBank annotations projected onto dependency heads. The repository's
[CDLA Sharing 1.0 license](https://github.com/UniversalPropositions/UP-1.0/blob/b955f2aa8295834fcd0256c131de641116a8443a/LICENSE)
and the upstream English EWT/PropBank attribution requirements remain relevant.
Raw source text, labels, weights, vectors and journals containing licensed text
stay outside Git. Source disjointness does not rule out model pretraining overlap.

## Pipeline and evaluations

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle11_agent --root NEW_MAIN
.venv-semantic/bin/python -m experiments.semantic.cycle11_restart \
  --source NEW_MAIN --output NEW_RESTART
.venv-semantic/bin/python -m experiments.semantic.cycle11_scenarios --root NEW_SCENARIOS
.venv-semantic/bin/python -m experiments.semantic.cycle11_reasoning --output NEW_REASONING
```

Wrap these commands with the supervisor. The main harness runs 18 ordinary agent
cycles using deterministic local model transport; the restart harness loads saved
experience and runs three more cycles querying paths, frames and normalized
structures. Frame tools return bounded valid JSON pages to fit the ordinary
5,000-character result cap. `offset`/`limit` select pages; an oversized single
frame directs the caller to a projected structural query.

The native component driver is `cycle11_evaluate --kind graphs|chunks|roles
--split development|final --output NEW_DIRECTORY`. Gold trigger, argument head,
referent, role and complete atom interventions are separately named. UP role
heads are not complete argument-span gold. `cycle11_coreference` evaluates bounded
candidate oracles. `cycle11_learned_coref` evaluates the pinned local FastCoref
asset with exact character spans and 64 earliest model mentions; no model score
is calibrated and links remain tentative.

`cycle11_encode --split train|development|final --output NEW_DIRECTORY` produces
matched BGE/Mixedbread views. Training attempted 512 sources; three failed exact
tokenizer coverage and remain explicit missing inputs. The original interrupted
run and all partial caches are preserved. `--reuse` validates contracts, corpus,
source IDs and checksums; partial recovery additionally requires the recorded
recovery metadata. Do not copy or strip source characters to conceal failures.

`cycle11_relations --train --cache TRAIN_CACHE --output FIT_DIRECTORY` fits all
six same-positive scorers. Evaluation uses `--split`, `--cache`, `--fits` and
`--output`. Missing encoded inputs retain zero relation outputs and all gold in
the end-to-end denominator; conditional recognition/calibration claims are blocked.

`cycle11_alignment --fit --pairs N --direction bge-to-mxbai|mxbai-to-bge --cache
TRAIN_CACHE --output FIT_DIRECTORY` supports exactly 1k/5k/10k/25k/50k. There are
31,229 distinct atom and 104,726 ordered-relation training observations; 50k atom
cells are blocked, with no row duplication. Evaluate each completed fit using
`--split --cache --fits --output`. Target-native vectors are a separately charged
control; mapped queries use source vectors only. An unencodable matched gallery
blocks primary transfer instead of silently reporting a successful subset.

`cycle11_lock` writes immutable development selection and calibration records.
Commit implementation and locks before any final scoring. Final cohort access
checks a clean tracked selection and frozen source hashes. `cycle11_neural_checks`
uses the first 24 final sources for matched contextual/isolated/batch-8 costs and
positive predicate quality. Its `--verification` mode freshly encodes the first
eligible input in that fixed cohort, after controls on both models; all rejected
inputs remain visible. Exact Unicode, padding, prefix/suffix influence, target
switching, long windows, orthogonal invariance and native relation attachment are
included. The 600-second neural verification reserve remains intact.

The published run executes the complete 24-source cost comparison from the fresh
detached checkout with caches disabled, so it also supplies fresh inference
verification; it does not report an additional `--verification` run.

## Opt-in configuration and fresh verification

Start the existing single AtomSpace owner and ingress worker as in Cycle 9.
Use `atomspace.cycle11: true`, `selection: "role"`, `span_budget: 64`,
`identity_policy: "strict"`, `feedback: true` and an explicit scheduling policy
(`fifo`, `priority`, `graph` or `event`). Set `ITER_SEMANTIC_CONFIG` and the intended
conversation ID only for that process. Experimental defaults remain disabled.
Old completed messages without the composition marker require fresh isolated
ingest; there is no automatic migration.

An optional encoder can supply `relation_scorer` and `relation_manifest` containing
the exact mean-prefix contract, scorer SHA, `feature_kind` and matching width.
The neural-check receipt is an executable native attachment example. Cold neural
work belongs in the worker because an ordinary tool subprocess may time out first.

Use a fresh detached checkout for the complete suite, real main/restart, scenarios,
corpus reconstruction, selected cached refits and cache-disabled inference.
`cycle11_verify --kind fits` compares all numerical arrays at absolute tolerance
1e-10 and nonnumeric arrays exactly. Record both checkout revision and reused
environment. Publish only after all jobs terminate and artifact/resource audits
finish. Push to `fork/research/semantic-perception` without force, then verify the
full local HEAD, remote Git ref and GitHub API SHA agree and the tree is clean.

Post-lock publication uses `experiments.semantic.publish_cycle11` for fixed
metrics/figures and then `--resources` after all jobs terminate. The separately
labeled `audit_cycle11_predicates` and `audit_cycle11_recognition` drivers are
post-final diagnostics. They preserve frozen selections and primary measurements;
their results are not retroactive confirmatory gates. Reporting and these two
diagnostic drivers are outside the frozen primary source-hash list.
