# Reproducing Cycle 13

Use branch `research/semantic-perception` in `machieke/iter`. The prior baseline is `3ee271c6a039135efe1b0823cb8f6a454cf3b97a`. The final selection lock identifies the implementation, model files, source hashes and development decisions frozen before sealed labels were opened.

The local environment is reused, not independently installed. Required assets are the pinned PeTTa and easypy revisions in the package matrix, `.venv-semantic`, the existing spaCy model, `.semantic/cycle-4/models/1`, the pinned Re-DocRED and UP source checkouts and the pinned FastCoref directory. Raw assets and private journals are not distributed in Git. Public data locks specify source revisions, exclusions, counts and artifact hashes.

Every substantive command runs under `experiments.semantic.cycle8_resources` with `--root .semantic/cycle-13`, a unique job name, a bounded timeout, and `--inference` for any encoder/resolver work. Never reset an existing resource window. The protocol reserves verification time and limits registered RSS, new artifact bytes, free disk and monitoring gaps. Commands, actual Git revisions, failed attempts, logs and samples remain in the job ledger. Edits, metadata, hashing and publication verification are outside the registered-job accounting.

The execution order is:

1. Reproduce the baseline test suite in a detached checkout. Build fresh sealed corpora with `cycle13_corpus`; preregister the protocol and resource plan.
2. Encode train/development with `cycle13_encode`; run `cycle13_selection --train` and `cycle13_selection --split development` on identical registered universes. Save the selected cell in `cycle-13-selector-development.json`.
3. Run native registration controls, `cycle13_roles`, `cycle13_learned`, `cycle13_identity` and `cycle13_neighborhoods` on development. Neighborhood curves share a deterministic bounded search prefix and conservatively charge the full search to each cap; native publication and auxiliary pooling remain separately measured.
4. Fit `cycle13_relations --train` and three-seed `cycle13_relation_fits`. Evaluate predicate alternatives on the development neighborhood cache. Freeze selection and calibration, stage all semantic code and commit before any final label access.
5. Run the same sealed-final component drivers. `cycle13_common.cohort` requires the committed selection, a clean semantic working tree, exact frozen source hashes and matching corpus/label hashes. Labels are resealed immediately after loading. Do not select or retune from final metrics.
6. Run authored `cycle13_scenarios`, randomized repeated `cycle13_anytime`, `cycle13_constraints`, growth and the actual `cycle13_agent` main-loop harness. Failures remain in the census even after repairs.
7. In a fresh detached checkout at the implementation lock, reuse only the declared environment/assets. Run the full tests, `cycle13_verify` for deterministic selected refits and fresh corpus hash reconstruction, fresh cache-disabled `cycle13_neural_checks`, authored native replay/rebuild and actual main-loop/restart. Keep reused features, fresh inference and independent installation claims distinct.
8. Generate reports, paired source bootstrap gates, plots, resource and neural ledgers, failure census and artifact manifest. Commit reporting, push only to `fork` without force, and compare local HEAD, remote Git and GitHub API SHAs. Finish with a clean tree.

Example opt-in worker options are `cycle13: true`, registration `high-recall` with cap 512, the locked `selector`/`selected_budget`/`selection_factor` and optional `selection_model`, a configured contextual encoder for a contextual model, a reversible identity policy, and a bounded neighborhood policy. A frozen ranked neighborhood control requires `selector: none`. Optional `predicate_model` and `predicate_features` emit unverified alternatives only. `use_priors` defaults to false. Production defaults, unconditional identity unions and ontology promotion remain disabled.

The machine-readable validation report distinguishes exact journal restart from fresh semantic rebuild. Only transaction `Delta` hashes and declared `OPERATION_COST` timing telemetry are excluded from semantic rebuild equality. Raw numerical refit/score drift must remain within `1e-10`; encoder padding controls retain their separately declared tolerance.
