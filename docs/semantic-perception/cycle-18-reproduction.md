# Cycle 18 reproduction

Final implementation/evaluator/selection freeze: `c168f167c8e229e222ea2f87c477fd0002346336`. Acceptance orchestration and fresh-checkout verification use this commit; R17 and reused development receipts retain their separately pinned builds. Later publication commits contain reporting only.

Cycle 18 starts at `dd64bfd911abd0a980b080f712ff104167f90775`. R17 is the exact nominated R2 runtime `7a644b41992754ddc765b4db7782cd72fb43cf43`, with the eighteen common-harness files pinned in `cycle-17-selection.json`. R18 production variant 1 is `e88bca6f3896cb441842e2d27767a6acba49455c`; final variant 2 production bytes are `ed1c46c3548ff64415d3875f3815d503f4a4cb5b`. Its isolated rehearsal checkout is `568c7cdf754d3a3572222ae270c995c200243232`. Later evaluator/reporting commits do not constitute additional runtime variants. The committed `cycle-18-selection.json` pins the final implementation, evaluator, profiles, expected inventories, inputs, schedules and resource contract; the acceptance receipt records its commit.

The original private evidence root is `/data/iter-cycle18-20261217`, linked as `.semantic/cycle-18`. Its absolute inference window is 2026-12-17 11:16:03.977672–15:16:03.977672 UTC, with the last twenty minutes reserved for verification/publication. The numerical window ends at 19:16:03.977672 UTC. Numerical admission never extends inference permission. Never reset these clocks or overwrite an original attempt.

Reproduction requires a separate checkout and new output root, a newly declared resource window, and the same installed assets. In an isolated `.semantic` directory, link the historical asset directories and link `cycle-18` to the new root. Reuse the pinned `.venv-semantic` and native PeTTa installation `/tmp/iter-cycle5-petta-clean-akvg6w11` at `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. Package versions, parser file hashes and encoder hashes are in the environment/assets locks. This verifies a source build using installed assets; it is not an independent installation. Private/licensed inputs, weights, vectors and journals are not distributed in Git.

Create an R17 detached checkout at its pinned revision beneath the new root. Copy only the common-harness files from the Cycle 17 semantic/evaluator freeze `4f4f2772a84f63aabdbef0b32e09732aedd0cda3`, checking every hash against `cycle-17-selection.json`. Link that checkout's isolated `.semantic/cycle-17` to the **new Cycle 18 root** because the unchanged historical harness uses that path for supervision. Other asset links still refer to the pinned installed assets. `cycle18_accept.verify_r17` verifies runtime and harness bytes separately before execution.

Initialize `resource-limits.json`, `primary-tier.json` and `numerical-tier.json` in the new root using the limits in `cycle-18-resource-plan.json`: 16 GiB aggregate registered RSS, 6 GiB new artifacts, at least 20 GiB free disk, five-second maximum sampling gap, two inference threads, four/eight-hour absolute windows and a twenty-minute reserve. Every substantive package uses the supervisor:

```sh
TMPDIR=/data/NEW-ROOT/tmp .venv-semantic/bin/python -m experiments.semantic.cycle16_supervise \
  --root .semantic/cycle-18 --name UNIQUE --inference --timeout 1800 -- \
  .venv-semantic/bin/python -m experiments.semantic.cycle18_worker \
  --output .semantic/cycle-18/UNIQUE --profile S18 --phase development
```

Worker phases are `development` (24 new prefixes), `acceptance` (24 prelocked authored variants), `exposed` (all 60 Cycle 17 prefixes), and `legacy` (47 checkpoints in 36 scenarios). Profiles are R18, S17 and S18. The R17 legacy comparator uses its historical `cycle17_worker --profile R --phase legacy` in its detached checkout. The S legacy adaptation retains original-source attribution and restores ambiguity after clarification-only withdrawal. Expected candidates come from locked source spans, never from the tested parser or resolver. Variants remain authored engineering evidence.

The fixed package driver preserves each original job receipt and skips attempted names on scheduler resume; it does not retry failures:

```sh
TMPDIR=/data/NEW-ROOT/tmp .venv-semantic/bin/python -m experiments.semantic.cycle18_packages --phase workers
TMPDIR=/data/NEW-ROOT/tmp .venv-semantic/bin/python -m experiments.semantic.cycle18_accept
TMPDIR=/data/NEW-ROOT/tmp .venv-semantic/bin/python -m experiments.semantic.cycle18_packages --phase verification
```

These commands supervise each child themselves. The worker driver runs the final S17 development control, both new-variant arms, the two original S17 exposed cohorts, R17/R18/S17 legacy controls, and the 54-source component regression. Final S18 development, exposed and legacy results and the 48-source development component comparison are retained from development under identical production/profile/fixture/evaluator bytes. The reuse record identifies exact agreement and exposure. The first combined exposed S18 run failed after 37 correct checkpoints; preserve that failure. Its first thirty checkpoints supply the original development cohort, and a separate thirty-prefix variant run repeats seven observed prefixes and supplies the remaining twenty-three. These are sixty distinct checkpoints, not sixty-seven.

The main driver executes exactly fourteen runs in the locked counterbalanced order. Individual entry points are `cycle18_agent --root OUTPUT --profile R18|S18 --scenario ordinary|correction|journey-recovery|journey-concurrent`; correction also uses `--warm`. R17 uses unchanged `cycle17_agent --profile R` from its detached checkout. All use real `iter.metta !(main)`, four CPUs 4–7, two owned busy processes and deterministic local transport. Startup, admitted warmup, helpers, waits, reconstruction, verification, final send and clean exit count toward 240 charged seconds. Core/journey limits are 16/24 calls, five seconds per helper and 5,000 characters per serialized answer envelope. OS caches and external host load are uncontrolled. This is an engineering workflow test, not autonomous LLM planning or general language-quality validation.

The new production runtime is explicitly gated by `ITER_RUNTIME_V18=1`, alongside the retained `ITER_RUNTIME_V17=1` runtime path. The Cycle 18 adapters set these flags for their experiments. Semantic-profile choice is separate: R18 preserves v16 semantics, S17 is an experimental control, and S18 is the ineligible diagnostic admission profile. No default or permanent-promotion setting is enabled.

`cycle18_verify --mode inventory|profile|controls|assets|annotation|faults|neural --profile R18|S18 --output OUTPUT` exposes the recorded integrity procedures. The six diagnostic executions and two main rehearsals are a fixed development allocation, including their failed attempts; these entry points do not authorize additional retries. Fresh neural verification includes reuse, explicit eviction/re-encoding and padding. Raw-score tolerance is `1e-10`; padding tolerance is separately `1e-5`. Native parity excludes only Delta transaction hashes and OPERATION_COST timing; candidate, source, Support, dependency, role and scope differences remain visible.

Run the full suite from a fresh detached checkout of the committed freeze, with the same asset links, as `.venv-semantic/bin/python -m pytest -q`, supervised with `--inference --verification` within the absolute neural deadline. Run Ruff over changed Python modules and `git diff --check`. The historical 395 tests are a baseline, not a required count.

After all experiment processes have stopped, regenerate numerical reports and resource accounting:

```sh
.venv-semantic/bin/python -m experiments.semantic.cycle18_report
.venv-semantic/bin/python -m experiments.semantic.report_cycle18_comparisons
.venv-semantic/bin/python -m experiments.semantic.report_cycle18_resources
.venv-semantic/bin/python -m experiments.semantic.report_cycle18_results
```

Reconcile the gate decisions and narrative reports against those receipts. Generate `cycle-18-artifacts.json` last, after report contents stabilize, with `.venv-semantic/bin/python -m experiments.semantic.report_cycle18_artifacts`. The results renderer is reporting-only code added after the freeze; it applies the locked gates to existing receipts and never executes or retries a trial. It also generates the candidate-version audit and separates observed CURRENT receipts, final-answer freshness metadata and mandatory-action completion in the main delivery audit. The manifest excludes itself, source checkouts, temporary test directories, symlink targets and the post-push private publication receipt. Runtime/evaluator locks separately pin source checkouts. Invalid/unexecuted main cells remain unavailable; valid failed attempts receive 240-second penalized cost. Nested timing counters are not added to charged wall time. Missing counters remain unknown.

Independent review still uses `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md` and `annotation-pilot-coordinator-v2.zip`. No replacement packet, queue or coordinator bundle was generated. The packet hash remains `6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670`. The existing packet actually contains twenty standalone messages plus ten sequences; preserve that composition. The import protocol/blocker records distinguish marked mechanical test fixtures from genuine reviews. Final review material remains sealed, actual review counts remain zero, and independent quality/calibration remains `BLOCKED_ANNOTATION`.

Publication uses only `fork` (`ssh://git@github.com/machieke/iter`), branch `research/semantic-perception`, without force. Verify local HEAD, the remote Git branch and GitHub API branch SHA agree. The public publication receipt identifies the already verified report revision; the final post-push receipt stays outside Git to avoid a self-referential commit hash. Verify frozen hashes and reproduction entry points in the final published checkout and leave the delivery worktree clean.
