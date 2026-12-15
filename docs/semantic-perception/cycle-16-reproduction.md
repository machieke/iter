# Cycle 16 reproduction

The semantic implementation, evaluator, selected profiles, fixture expectations, resource plan and acceptance schedules are frozen at `bfe949ca3a81febcc611a8d0fd320fff3ee2e715`. The published Cycle 15 baseline is `a9805eca106dda3084c72d8672069e14e176e815`. Later commits contain reports and read-only supplemental audits; they do not replace the frozen source hashes. `cycle-16-selection.json` records exact effective profiles and locked file hashes.

Private output root: `/data/iter-cycle16-20261215`, linked from `.semantic/cycle-16`. The original root filesystem failed the 20 GiB admission requirement; no substantive experiment ran before the new output filesystem was admitted. No shared assets were deleted. The baseline and frozen verification worktrees are `baseline` and `verified` beneath that root. Both reuse the same pinned `.venv-semantic`, private corpora, encoder, parser and PeTTa installation. Fresh source verification is not an independent installation.

The retained environment is Python 3.11.14, BGE-m3 revision `5617a9f61b028005a4858fdac845db406aefb181`, and PeTTa at `/tmp/iter-cycle5-petta-clean-akvg6w11`. Actual package versions, parser/model hashes and licenses are in `cycle-16-environment.json`; model/profile/raw-score receipts are in `cycle-16-asset-lock.json`. The 48 UP development and 54 UP regression sources retain their historical exposure. Corpus hashes and exposure history remain in the immutable Cycle 15 data lock. The unmatched token-head loss remains in the original component denominators.

Recorded commands use this supervisor prefix, with unique job and output names:

```sh
TMPDIR=/data/iter-cycle16-20261215/tmp .venv-semantic/bin/python \
  -m experiments.semantic.cycle16_supervise --root .semantic/cycle-16 \
  --name JOB --inference --timeout SECONDS -- COMMAND
```

Every actual command, source revision, status, sampling interval and cleanup receipt is retained in `.semantic/cycle-16/jobs/` and summarized in `cycle-16-resource-ledger.json`. The four-hour neural/eight-hour numerical windows began at 2026-12-15 14:28:55.382258 UTC, with twenty minutes reserved for verification. These historical deadlines and failed output names cannot be reset. A future reproduction needs its own authorized output root and absolute windows; the archived command record is not a license to bypass expired admission.

The sequence is baseline tests → development worker pilots → component controls and composition → targeted mechanism ablations → native/transport/restart/fault verification → committed selection → exposed regression, frozen worker acceptance and actual-main repeats/journeys → fresh source verification and reporting. No fits were performed. The core commands are:

```sh
.venv-semantic/bin/python -m pytest -q
.venv-semantic/bin/python -m experiments.semantic.cycle16_worker --phase acceptance --profile reference-composition --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_worker --phase acceptance --profile reference --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_components --split regression --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_verify --mode parity --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_verify --mode faults --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_verify --mode dependencies --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_verify --mode neural --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_verify --mode assets --output OUTPUT
.venv-semantic/bin/python -m experiments.semantic.cycle16_matrix
.venv-semantic/bin/python -m experiments.semantic.cycle16_report
```

Acceptance accessors require the exact committed selection and unchanged implementation/profile/fixture/schedule hashes. The matrix launches each trial through the supervisor sequentially. Run acceptance matrix after other inference jobs have stopped. The deterministic local transport invokes the real `iter.metta !(main)` and persistent worker; it is an integration experiment, not live model evaluation. Ten historical core calls may require continuation calls, bounded at sixteen. Both profiles use the same policy. Two additional journeys have exact ingress/query/expected-prefix plans in `cycle-16-main-lock.json`. Each call must finish in five seconds and charged completion in 240 seconds including readiness, warmup, native probes, page reconstruction and clean main exit. Teardown is recorded separately.

Pages must come from the actual tool responses supplied to the main consumer. Native postmortem journals establish representation/delivery comparison only. The consumer follows returned cursors and verifies freshness; one stale restart is admitted. No private journal dereference completes an answer. Missing calls, prefixes or required records remain failures. The optional completion-file switch exits finite integration runs after their final scheduled send; normal persistent operation leaves it unset.

Native parity excludes only Delta transaction hashes and OPERATION_COST telemetry. Raw-score tolerance is `1e-10`; encoder padding tolerance is separately `1e-5`. Paired component intervals use 10,000 source resamples, seed 16 and the three-endpoint family at alpha .05/3, with micro scores recomputed from pooled counts. These describe exposed-source variability, not fresh confirmation or calibration.

The existing annotation coordinator entry point remains `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md`. The version 16 projection supplement is `cycle-16-annotation-handoff.md`; packet, forms, splits and original labels are unchanged. No independent reviews have arrived. Private/licensed text, weights, vectors, reviewer materials and journals stay outside Git. Public fixtures are authored diagnostics.

Publication uses `git push fork research/semantic-perception` without force. Verify local HEAD against `git ls-remote fork refs/heads/research/semantic-perception` and the GitHub branch API. The final SHA comparison is retained outside Git in `.semantic/cycle-16/publication.json`, avoiding a self-referential commit hash. Finish with a clean working tree.

The supplemental public `report_cycle16_*` helpers contain post-freeze read-only audits and reporting. They are outside the frozen semantic/evaluator source glob. Original private helper bytes and receipt hashes remain under the output root; public copies were formatted and unused imports removed. `report_cycle16_evidence` reconciles resources, failures and costs; `report_cycle16_results` renders final gates/prose only after all fourteen actual-main outcomes exist. These additions do not change semantic behavior, fixture expectations or sealed status.

After the final frozen `cycle16_report` pass, regenerate supplemental reports in this order:

```sh
.venv-semantic/bin/python -m experiments.semantic.report_cycle16_evidence
.venv-semantic/bin/python -m experiments.semantic.report_cycle16_results
.venv-semantic/bin/python -m experiments.semantic.report_cycle16_manifest
```

[The artifact manifest](cycle-16-artifacts.json) hashes public source/report files and retained private artifacts without publishing their contents. It excludes itself, the later publication receipt, detached checkouts, temporary files and shared assets covered by separate immutable locks. Keep original failed receipts; re-rendering reports does not authorize rerunning the exhausted acceptance schedule.
