# Cycle 17 reproduction

Semantic/evaluator/profile/fixture/query/resource/main-schedule freeze: `4f4f2772a84f63aabdbef0b32e09732aedd0cda3`. Published C16 baseline: `b689a644f3d8c4fbc81f84c0718304e6ce550924`. B runtime build: `cae3f6e3ab2b9ea77d4c82d51bff5316e332b123`; R1: `bc38d867f4c9e63c9fcb1758f8de290dd6e4a138`; nominated R2: `7a644b41992754ddc765b4db7782cd72fb43cf43`. Later commits contain reports only. Exact runtime and common-harness bytes are pinned separately in the build manifests and selection lock.

Cycle 16's original semantic/evaluator lock remains `bfe949ca3a81febcc611a8d0fd320fff3ee2e715`. Its subsequent reporting commits, published receipts and historical expectations remain unchanged.

The original private evidence root is `/data/iter-cycle17-20261216`, linked at `.semantic/cycle-17`. Never reset its absolute windows or overwrite its receipts. Reproduction requires a separate checkout and admitted output root, a new declared resource window, and the same pinned local assets. In that checkout, create an isolated `.semantic` directory, link the historical asset directories read-only where practical, and link `cycle-17` to the new output root. Create B and R2 detached runtime checkouts beneath it from the pinned commits. Reuse the pinned `.venv-semantic`, PeTTa, parser, encoder and system helper interpreter. This reproduces a source build using installed assets; it is not an independent installation.

Before inference, create the resource-limit and absolute primary/numerical-tier receipts using the exact limits in `cycle-17-resource-plan.json`, including the twenty-minute verification/publication reserve. Every substantive command is supervised:

```sh
TMPDIR=/data/NEW-ROOT/tmp .venv-semantic/bin/python -m experiments.semantic.cycle16_supervise \
  --root .semantic/cycle-17 --name UNIQUE --inference --timeout 900 -- \
  .venv-semantic/bin/python -m experiments.semantic.cycle17_worker \
  --output .semantic/cycle-17/UNIQUE --profile S --phase development
```

Worker phases are `development`, `legacy` and `acceptance`. Acceptance verifies the committed lock; `--names` selects explicitly listed case names. The six sealed variant names are in the fixture lock. R's legacy checker stays unchanged. S's legacy adaptation changes clarification source attribution to the retained original observation and changes clarification-only withdrawal to restored ambiguity; original C16 receipts remain untouched.

`cycle17_accept` reproduces the full schedule, including redundant reruns of development/legacy prefixes. The recorded execution reused the already completed final development/legacy receipts to preserve the fixed window, then ran only the six sealed variants per arm. See `cycle-17-execution-reuse.json` for source-hash comparisons and explicit phase/exposure accounting. No source, expectation, evaluator, main schedule or gate changed. The exact continuation, verification and tracing-follow-up scripts are archived with hashes in [execution scripts](cycle-17-execution-scripts.json); their absolute paths identify the original evidence root, which must not be overwritten. All fourteen main cells retain their frozen counterbalanced order and original bounds; there is no replacement or expanded retry matrix.

Main execution uses `cycle17_agent --root OUTPUT --profile B|R|S --scenario ordinary|correction|journey-recovery|journey-concurrent`; add `--warm` for correction. B and R commands must run from their pinned runtime checkouts after copying the identical locked harness files. The real entrypoint is `iter.metta !(main)` with two busy processes and inherited affinity 4–7. The local deterministic transport tests engineering behavior, not generative model quality. It uses no paid API. All startup, warmup, status waits, paging, reconstruction, verification and clean main exit count toward 240 seconds. OS caches and competing host work are uncontrolled.

`cycle17_verify --mode revisions|faults|parity|neural|assets|controls --profile R|S --output OUTPUT` runs the integrity checks. `neural` performs fresh/reused/evicted inference and padding checks without fitting. Raw-score tolerance is `1e-10`; padding tolerance is separately `1e-5`. Native parity excludes only Delta transaction hashes and OPERATION_COST timing. The full suite runs as `.venv-semantic/bin/python -m pytest -q` in a fresh detached checkout of the freeze with the pinned asset links. `--verification` admits only verification work within the reserved window.

Regenerate the reports only after all jobs have stopped, in this order:

```sh
.venv-semantic/bin/python -m experiments.semantic.report_cycle17_dependencies
.venv-semantic/bin/python -m experiments.semantic.report_cycle17_evidence
.venv-semantic/bin/python -m experiments.semantic.report_cycle17_results
.venv-semantic/bin/python -m experiments.semantic.report_cycle17_artifacts
```

The artifact manifest is last so it hashes the completed reports and receipts. These helpers are outside the frozen semantic/evaluator glob; post-freeze reporting changes do not change the acceptance decisions. Missing milestones remain null, failed valid attempts cost 240 seconds, and invalid/unexecuted comparisons receive no free penalty credit. The resource ledger retains each exact job command and source revision; the build manifests identify which detached working directory supplies B or R2. Private text, vectors, weights and journals remain outside Git.

Independent review still uses `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md` and the existing coordinator bundle. The v17 projection supplement is `cycle-17-annotation-handoff.md`; packet, forms, splits and original labels are unchanged. No completed review file was found. Reviewed counts remain zero and calibration remains `BLOCKED_ANNOTATION`.
