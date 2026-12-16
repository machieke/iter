# Cycle 17 — Reliable Execution and Reversible Contextual Memory

## 1. Mission and execution contract

Implement, evaluate, document, commit and publish Cycle 17 in `machieke/iter`, branch `research/semantic-perception`, using the verified `fork` remote. Published baseline: **`b689a644f3d8c4fbc81f84c0718304e6ce550924`**. Read applicable repository instructions and inspect the actual starting branch. Preserve intervening and unrelated work; record a different starting HEAD without resetting it or rewriting the pinned comparison.

The goal remains native contextual cognition: messages create concept, occurrence, event and relationship atoms that Iter can use within a finite budget, retain under ambiguity, and revise when evidence changes.

This cycle has four priorities:

1. Reduce the measured warmup/native-interaction and dynamic Python startup costs while preserving semantic behavior.
2. Verify the actual alternatives retained for ambiguous references.
3. Restore the interpretation supported by remaining evidence when a clarification is withdrawn, without reviving a withdrawn original observation.
4. Deliver these behaviors through the real worker and main-loop tool interface with explicit progress, deadlines and provenance.

Use the **Cycle 16 selected `reference-composition` policy** as the semantic baseline, not its weaker pre-composition reference. Its effective profile ID is `executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196`. Verify its complete fields and asset hashes from the published lock. Keep encoder, parser, trained weights, candidate bounds, role mappings, sharing rules and numerical thresholds fixed except for the explicitly declared contextual-revision treatment. No model fits, embedding/rotation sweeps or ontology expansion are required.

Keep experimental defaults off, identity decisions reversible and permanent promotion disabled. Complete authorized local work and research-branch publication without routine approval pauses. Paid API/GPU use, buying annotations, contacting reviewers, transmitting private data externally, deployment and default-branch merging remain outside scope. Missing independent reviews must not block implementation or engineering verification.

## 2. Baseline evidence and questions

Read the pinned Cycle 16 results, protocol, effective profiles, main/worker receipts, costs, native role audit, transport contract, validation and reproduction guide. Preserve the semantic/evaluator lock `bfe949ca3a81febcc611a8d0fd320fff3ee2e715` and historical post-freeze reporting provenance. Reproduce relevant baseline receipts and the published 391-test suite in an isolated checkout with pinned assets. [Results][results], [reproduction][reproduction].

| Verified finding | Cycle 17 consequence |
|---|---|
| Selected worker semantics 47/47 prefixes across 36 authored scenarios; repaired reference 40/47 | Preserve demonstrated behavior; prefixes are not independent population samples |
| Main runtime 10/14, useful answers 9/14; selected profile useful 6/8 | Keep completion, fidelity and semantic correctness separate |
| Four correction trials fail during admitted warmup, before main launch, with zero tool calls | Diagnose cumulative warmup work, not answer truncation |
| Failed traces record 7,868–8,604 native RPCs, 182.48–196.26 RPC seconds and one encoder forward | Identify the call sites and costs before choosing an optimization |
| One successful 220.97-second run records 150.21 seconds of dynamic import/startup time | Remove unnecessary helper startup and repeated discovery work |
| Both targeted journeys pass, but take 234.7 and 218.3 seconds | Improve execution margin while retaining the same time boundary |
| Current checker omits semantic comparison of candidate/alternative contents | Add expected-set checks, not just UNRESOLVED/status checks |
| Clarification withdrawal is tested as zero active repair answers with history retained | Add explicit recovery of still-supported unresolved observations |
| Role/head component sets are unchanged on 48 development and 54 exposed regression sources | Preserve the compatible component projection and report its limited scope |
| Independent reviewed labels remain zero | General contextual quality and calibration remain unavailable |

These are historical observations, not Cycle 17 results. Recorded RPC time includes client-side waiting; dynamic startup is nested within function timings. Do not sum overlapping durations or assign the slowdown to a particular rule without matched evidence. [Costs][costs], [main results][main-results], [checker][checker], [withdrawal verification][verification].

## 3. Invariants and comparison arms

Native PeTTa remains the semantic authority. Journals provide recovery; SQLite retains ingress and lease duties. Python indexes and caches are rebuildable views. Preserve exact event identity, participant collections, scope, source versions, active evidence, ambiguity and historical interpretations. Source text stays data in the contextual perception space; it must not become executable MeTTa or an instruction inserted into `&self`.

Declare three arms:

| Arm | Meaning |
|---|---|
| **B** | Published Cycle 16 selected semantics with common measurement instrumentation and the locked comparison harness |
| **R** | B plus the admitted runtime optimizations; semantic decisions, native graph meaning and answer contract remain unchanged |
| **S** | R plus one versioned contextual-revision treatment: audited alternatives, precise dependency handling and recovery |

B versus R measures execution. R versus S measures contextual revision. Keep these questions separate in selection and reporting. Runtime improvements must not be credited to a semantic change or obtained by skipping work, shortening input, dropping alternatives or weakening correctness.

Pin B's runtime implementation/build as well as its semantic profile. A matching semantic profile alone cannot prove that the historical execution path was actually used.

Use a separate runtime/build fingerprint for performance configuration. Preserve the existing semantic effective profile for R where possible. If a necessary profile metadata change affects identifiers, declare the correspondence before comparison and publish all raw differences; no arbitrary semantic-field exclusion is allowed. Within each profile, worker/offline and restart parity remain exact under the established transaction-hash/operational-timing exclusions.

No cache, mapping, recovery, repeated page or replay may create independent observational weight. A new interpretation must retain the original observation group and dependency provenance. Preserve existing source-correlation rules; distinct message IDs do not by themselves establish independent evidence.

## 4. WP01 — Attribute costs before changing execution

### 4.1 Trace the two measured boundaries

Instrument the selected path with correlated request and operation IDs, distinguishing:

- Worker/model/parser readiness and warmup admission/completion.
- Registration, candidate/role preparation, native queries, guards, publication and progress bookkeeping.
- Client serialization/connect/send/receive/decode, server queue/lock wait, native execution and journal/storage work where observable.
- Helper-process startup/imports, metadata discovery, transformation discovery, function execution and cleanup.
- Answer assembly, packing, paging, consumer reconstruction, freshness checks and readiness waits.

Propagate trace IDs across the native service boundary if needed; the current client-only request ID is insufficient for server attribution. Include direct-owner operations where they materially affect the measurement. Collect counts, payload sizes and nested/exclusive timings without publishing private text. Mark uninstrumented intervals and interrupted tails explicitly. Telemetry must not alter semantic revision hashes or evidence.

Measure the full lifetime of each dynamic helper, including work before and after the current entry timestamp. Moving an import across a timer boundary is not a speed improvement. For native work, count underlying native evaluations as well as RPCs; combining requests does not by itself establish that computation disappeared.

Use the existing supervisor and traces. Do not create a replacement observability platform. Compare a small common workload with instrumentation enabled on both arms and check that tracing itself does not change outputs or dominate execution.

### 4.2 Diagnose the observed scaling

Inspect actual call sites around `AtomClient.request`, native query/apply, registration and operation preparation. The client currently opens a new Unix socket for each request. Determine whether repeated full scans, repeated guards, repeated serialization, round trips, native evaluation or storage dominate; socket count alone does not establish the cause. [Native service][service].

Inspect `LLMLoop`, `run-worker` and `dynamic_worker`. Metadata/description discovery currently occurs repeatedly, and dynamic execution launches fresh Python processes whose top-level imports precede dispatch. The encoder already lives in the persistent semantic worker. Distinguish those two kinds of startup. [Main loop][main], [dynamic invocation][utils-metta], [Python helper][utils-python].

Use the exact long warmup input and ordinary input from the frozen harness. Do not replace the warmup with a shorter successful example, start its timer after encoding, or exclude unfinished admitted jobs. Record CPU affinity, controlled load, filesystem, asset-cache conditions and residual processes between trials; the later-repeat slowdown is not yet causally explained.

## 5. WP02 — Implement bounded runtime repairs

### 5.1 Reduce unnecessary dynamic startup

Start with the least invasive measured changes: separate a minimal `--invoke` bootstrap from imports that the helper action does not need. Preserve fresh target-module loading, process-group timeout cleanup and dynamic tool/transformation behavior. Add metadata/description reuse only if repeated discovery remains a measured material cost.

Cache only metadata whose freshness contract is explicit. Key it by the relevant implementation/configuration fingerprint, with a conservative uncached fallback for state-dependent or unsupported metadata. Detect file edits, signature/description changes, deletion, rename and recreation. A timestamp alone is insufficient if contents can change without a distinct timestamp. Account for relevant dependencies and environment/configuration inputs; do not silently treat dynamic code as static text.

A persistent helper is optional only if the simpler repair leaves a demonstrated dominant cost. Preserve per-invocation isolation/state semantics, request IDs, exception behavior, deadlines and cleanup. Do not introduce a general process-pool subsystem or several competing daemon designs merely to obtain a timing result.

Verify hot reload, malformed inputs, exceptions, cancellation and hung invocations. A timed-out helper must not publish a late result as a later request. Preserve process ownership checks and cleanup; do not kill unrelated processes. The normal persistent agent and finite integration completion switch retain their meanings.

### 5.2 Reduce redundant native work

Choose at most one principal native optimization family justified by the trace: reuse a version-consistent read within an operation, add a bounded batch of native reads, or use an owner-maintained rebuildable index. A native query remains authoritative. The primary plan does not require persistent connections or a second semantic database.

If adding a batch, specify its item/byte/work bounds, consistency point, ordering, error behavior and deadline. Avoid unbounded lock ownership. Read batching must not silently become write batching. Any necessary write coalescing must preserve require/absent guards, transaction identity, version checks, partial-failure semantics and lost-ack reconciliation.

Caches/indexes must invalidate on relevant role/reference/scope/support changes, including changes within the same source-message version. They must survive rebuild correctly and avoid needless invalidation from unrelated contexts or telemetry. A cache miss or capacity limit must have a truthful bounded fallback, not incomplete data presented as complete.

Clear or reconcile affected read caches after any attempted write, including a lost or uncertain acknowledgement. Do not cache job completion or bypass native publication guards. Verify correction/refinement between a read and its guarded commit, and invalidate owner-dependent caches on restart.

Do not remove evidence, candidates, historical records or workload stages to reduce cost. Verify native semantic equivalence between B and R on identical inputs, including cancellation, correction, replay and restart. Preserve the existing socket/document limits and explicit capacity failures unless a separately justified compatibility change is locked before evaluation.

### 5.3 Make readiness independent of accidental slowness

Faster helper startup can let the agent request answers before perception has finished. The old import overhead must not serve as an implicit synchronization mechanism.

Lock one bounded, non-oracle readiness/continuation policy for both B and R. It may inspect the existing jobs/progress contract and actual answer statuses. It must not inspect expected gold predicates, wait until the checker passes, or add an uncharged fixed delay.

Distinguish a complete snapshot of the current native state from completion of the requested perception/revision work. A current empty or partial snapshot while work is pending must not masquerade as the finished answer. Interim results remain useful if their pending work and unresolved status are explicit.

Progress for S must include its recovery work, not only the original ingress job's old `done` status. A successful snapshot freshness check alone does not establish that the requested revision has finished.

All waits, polls, pages and retries consume the trial's existing call/time allowance. Do not wait for unrelated conversations to become idle. Preserve finite progress, cancellation and explicit incomplete outcomes. Lock this common consumer policy before paired timing so R is not penalized merely for reaching a read earlier, and B does not receive a different oracle schedule.

## 6. WP03 — Evaluate the alternatives actually retained

Extend the versioned semantic checker to inspect ambiguous-reference contents, using authored expected observations before ingress. Distinguish retrieved candidates from eligible interpretations, accepted bindings from alternatives, and mutually exclusive assignments from participants jointly present.

For each tested reference and visible prefix, expose through native state and the actual answer interface:

- Original occurrence/message/span and source version.
- Retrieved candidate occurrences and any applicable exclusion reasons.
- Eligible antecedents or alternative assignments, with context and dependency references.
- Accepted binding, or explicit unresolved/conflicting status.
- Whether admission was complete under the declared policy or a bound was reached.

For controlled fixtures with a complete expected inventory, require exact eligible-set agreement. Also report missing and spurious candidate counts so failures are diagnosable. Candidate expectations must not be generated from the resolver under test. An excluded quoted/wrong-context occurrence cannot count as a supported choice merely because it was retrieved.

When evaluating R, distinguish missing version-17 eligibility/progress metadata from a demonstrably incorrect candidate set. Use only a declared legacy adapter over R's actual native fields; do not fill missing eligibility from S's logic or expected labels. Missing required metadata fails the new completeness contract, while added visibility and corrected semantic choices are reported separately.

Preserve the fixed sixteen-candidate bound and declare its scope. A bound-hit case must remain explicitly incomplete/uncertain; it cannot claim to have ruled out every alternative. Do not raise the bound, broaden the resolver's language coverage or infer gender to make these tests pass.

Add checker mutations that remove a valid alternative, add an incompatible-context candidate, select a rejected candidate, alter dependency versions, or turn alternatives into simultaneous accepted participants. Preserve whole-event/participant-set checks, direction, scope, active evidence and page completeness. `UNRESOLVED` alone is not sufficient evidence that the underlying alternatives are correct.

## 7. WP04 — Recover interpretations after evidence changes

### 7.1 Preserve observation and interpretation separately

Retain an identifiable base observation and its still-supported unresolved interpretation. A clarification supplies a reversible contextual interpretation with explicit dependency versions. It does not replace the historical source text or create another independent observation.

Keep the base recoverable as history or an explicit alternative, not as a second accepted unresolved assertion alongside the resolved one. Provide one current interpretation envelope per original event, with multiple valid support paths attached and mutually exclusive bindings represented as alternatives.

Implement the following state transitions for the declared bounded cases:

| Evidence change | Required current result |
|---|---|
| Ambiguous original message arrives | Observed event remains available with the eligible alternatives and unresolved binding |
| Applicable authorized clarification arrives | The existing event receives the supported contextual binding; the observed pronoun and original source remain identifiable |
| Only that clarification is withdrawn | Unsupported binding/derivations retire; recompute or restore the interpretation justified by remaining evidence, including unresolved alternatives where appropriate |
| Original observation is withdrawn | Its event remains withdrawn; history is retained and recovery cannot resurrect it |
| One justification disappears but another remains valid | Preserve the interpretation still supported by the remaining path |
| Conflicting clarifications remain active | Apply the declared conflict/supersession policy; do not accept contradictory bindings simultaneously or silently choose latest arrival |

Limit the new lifecycle initially to existing supported constructions and at most two eligible active clarification evidence records per target occurrence, under the existing source-authorization rules. This does not authorize another speaker to reinterpret the original speaker's reference. Explicit authorized replacement may supersede; otherwise conflict stays explicit. A bound or unsupported construction must produce an honest unresolved/capacity state.

### 7.2 Make dependency removal precise

Audit `dependent_removals`, source-version invalidation and contextual binding publication. The current path removes dependent active Support and verifies no current repair answer. It does not demonstrate recovery of the original unresolved interpretation. [Dependency code][pipeline], [historical verification][verification].

Track the dependency of each affected interpretation/binding/support path sufficiently precisely to preserve unrelated facts in the **same message**, not just another source or context. Retiring a reference clarification must not erase a separate observation simply because both were interpreted from one message.

Distinguish a required set of dependencies for one derivation from multiple alternative justifications. Do not require every observed clarification if one valid path suffices. Preserve source grouping/correlation and do not infer independence from duplicate clarification processing. A native integrity fixture may test multiple Support paths when language extraction cannot construct them reliably; label it separately from automatic semantic success.

Withdraw unsupported PLN consequences promptly. Recompute valid consequences only from active premises, using the existing calculus. Do not copy old confidence values onto unsupported replacements or present internal PLN terms as calibrated perceptual probabilities.

### 7.3 Recover through bounded native work

Use the existing work/lease mechanism with explicit affected-interpretation, original-source, dependency-version, context/profile and revision identifiers. Recovery must be idempotent and distinguish successive revisions of one source; an old delta marker must not suppress a new legitimate update or revive an obsolete one.

Retire unsupported current interpretations atomically or guard reads so they cannot remain accepted while a multi-step repair is pending. Recompute from remaining active evidence, rather than blindly restoring an archived snapshot that may ignore later corrections.

If recovery is deferred, expose pending revision work and the still-observed event honestly. Do not declare the query complete while silently omitting that event. Finish within the declared finite work/time budget or return an explicit incomplete result. Dependency fanout and work bounds must be recorded; no silent truncation is permitted.

Reject stale publication if the original source, clarification, profile or relevant semantic revision changed during recovery. Replay, lost acknowledgement and restart must not duplicate evidential weight. A withdrawn original source always defeats a pending restoration based on its previous active version.

Add a versioned contextual-revision contract and preserve legacy behavior under historical profiles. Cycle 16's zero-answer withdrawal expectation remains valid for reproducing that old policy. Under the new contract, the desired current answer after clarification-only withdrawal changes explicitly; do not rewrite old receipts or count the intentional contract change as unexplained score drift.

## 8. Fixtures, controls and selection

Retain all 36 Cycle 16 worker scenarios and their historical 47-prefix receipts. Evaluate R with the legacy-compatible checker to establish semantic preservation. Evaluate R and S with the new checker on the same new expectations, marking intentional contract changes. Do not require S to reproduce the obsolete zero-answer recovery outcome while also requiring restoration.

Add at most twelve short source sequences: six development and six sealed wording/order variants, covering these six families:

1. Ambiguity → clarification → clarification withdrawal → restored ambiguity.
2. Original-source withdrawal, including withdrawal while recovery is in flight.
3. Two compatible or conflicting clarification sources, with explicit replacement distinguished from unresolved conflict.
4. Withdrawal of one justification while another remains active.
5. A mixed message containing an affected reference event and an unrelated event.
6. Stale publication, replay/restart and repeated resolve/withdraw cycles.

Include wrong-context/quotation distractors, candidate-bound overflow and missing/false alternatives through targeted contrasts or evaluator mutations. Preserve exact observed spans and original-source identities in expectations. Freeze each development expectation before ingress and the six variants before acceptance. Count sources/scenarios and prefix checkpoints separately; newly authored cases are not independent natural-dialogue annotation.

For R, require the same semantic answers and source/support behavior as B under the unchanged contract. For S, require correct alternative sets and the complete revised lifecycle, preservation of previously correct behavior outside the declared revision changes, and unchanged compatible UP argument/role/grouping outputs unless a documented intended dependency effect applies. Any such effect must be declared before acceptance, with full original counts retained; no post-result exclusion.

Use the fixed 48-source development and 54-source exposed regression cohorts as safeguards. No new relation benchmark or fitting is required. Global candidate scores, model weights and unaffected selection/identity payloads must remain unchanged. Component head metrics do not measure recovery or candidate-set meaning.

Nominate one R implementation on development using exact semantic equivalence, runtime integrity and measured cost; at most two cumulative optimization variants are admitted. Nominate one S treatment against that fixed R, using the new semantic contracts. If S fails, retain R as the research outcome and report revision failures. If R fails, retain the opt-in baseline and report both failures. Evaluate nominated candidates even when they fail eligibility; do not erase them through reference retention.

## 9. Paired runtime evaluation and actual-main journeys

### 9.1 Fixed limits and comparable work

Keep the real `iter.metta !(main)` entrypoint, persistent semantic worker, actual tool serialization, original two busy CPU processes and assigned CPU affinity. Keep **five seconds per tool call**, **240 seconds charged trial time** and the **5,000-character JSON envelope limit**. Preserve the existing Step observation label and report it separately from the capped envelope.

Charged completion is the latest of required native-job completion, required calls/consumer reconstruction finishing, and clean main exit. Include startup, model/parser readiness, full warmup, probes, waits, paging and freshness verification. Record supervisor/load teardown separately. Never replace a missing milestone with the historical 241-second sentinel as though it were a measured completion time.

Lock identical inputs, scope, workload stages, consumer readiness policy and cache conditions across a timing pair. Use the same admitted output filesystem and pinned assets. Report uncontrolled OS caches honestly. Run cells sequentially, reconcile cleanup after each, and keep unrelated inference jobs out of the acceptance matrix.

### 9.2 Twelve core runs: B versus R

Run the ordinary and loaded warm-correction scenarios, three paired repetitions each: **six pairs, twelve runs total**. Use selected Cycle 16 semantics on both sides. Counterbalance order within adjacent pairs, for example ordinary BR/RB/BR and correction RB/BR/RB, locked before execution. Preserve the full long warmup input and original correction work.

Preserve actual in-flight correction. Lock a non-oracle trigger using observed job/progress state and record that the replaced job was running when replacement arrived. Readiness handling must not wait for that original job to finish before admitting correction. Preserve this condition on both arms; do not force the race by an uncharged artificial pause.

The common core schedule has at most **16 total tool calls** per run, including readiness polls, continuations, retries and final verification. Lock required core actions plus deterministic conditional continuation behavior. No dummy calls are needed to consume an allowance; no after-failure cap expansion or gold-dependent wait is permitted.

B failures remain in the comparison and cost ledger. The new runtime gate concerns **R's six required runs**. Do not fail a repaired policy merely because its historical control still fails, and do not report the combined denominator as though every cell tested the new policy.

Report complete per-pair timings, output equivalence, call/page/operation counts and completion. Compare semantic preservation at corresponding completed prefixes and against fixed worker/replay references; do not demand equality between a timed-out B partial graph and R's completed graph. For pairs where both finish with matching semantic results, report paired time ratios, clearly limited to that subset. Retain all other pairs as failures/censored outcomes rather than dropping them.

Also report a fixed comparison cost: each correct, faithful completed run contributes its charged time; any failed or incomplete run contributes a **240-second penalty**. Actual consumed time remains separately reported. The engineering target is at least **20% lower mean penalized cost across the six matched pairs**, no increase in that mean cost within either scenario, and R completing all six runs correctly. This is a declared finite-budget engineering target, not a population speed estimate or significance test. Report raw samples; six controlled pairs do not justify general reliability or tail-latency claims.

Precisely, `C_i = t_i` only when runtime, semantic correctness, fidelity, freshness and all call/time budgets pass; otherwise `C_i = 240` for a valid attempted run. Define benefit as `1 - mean(C_R) / mean(C_B)`, not the mean of individual percentage reductions. Report each scenario's means alongside the combined value.

All six pairs must be valid attempted comparisons. A wrong revision/profile, incompatible harness, missing assets, broken measurement or unexecuted cell is invalid/unavailable, not free 240-second credit against B. Define validity checks before trials and retain every such failure in accounting. An unresolved invalid pair prevents a measured-benefit pass; it does not authorize an expanded acceptance retry budget.

### 9.3 Two S lifecycle journeys

Run at most **two additional main-loop journeys** on S:

- An ambiguous observation, a resolving clarification, withdrawal of that clarification, recovery of the supported unresolved interpretation, and restart/readback.
- A mixed-message or remaining-justification case with a concurrent correction, rejection of stale recovery/page state, preservation of unaffected evidence, and complete current delivery.

Forecast mandatory pages and status checks on development. Each new journey may use at most **24 total calls**, explicitly distinguished from the 16-call core matrix, with the same five/240-second limits. Lock exact ingress and expected-prefix schedules before acceptance. If a proposed journey exceeds the cap, define a smaller complete query scope before the lock; do not hide missing results or raise the cap afterward.

Use actual returned data to follow continuations and recovery progress. Every required prefix must be observed; a correct final state cannot excuse skipping the original ambiguity or transiently exposing an unsupported binding. Native postmortem reads may compare fidelity but may not complete the consumer's answer.

There are at most **14 acceptance main runs**: twelve B/R core runs and two S journeys. Gate/report R core completion as 6/6 and S journeys as 2/2 separately. Do not claim S passed the whole core latency matrix; its main-loop evidence is these two journeys and any explicitly labeled development rehearsal.

Limit development to at most two actual-main rehearsals and a small preregistered native/helper diagnostic set, at most eight bounded diagnostic executions across B and the two cumulative runtime variants. These are separate from acceptance. Preserve all failed attempts; do not turn an execution cap into an unreported retry allowance.

## 10. Locked gates and evidence interpretation

| Gate | Required result |
|---|---|
| Runtime semantic preservation | B and R preserve native semantics, evidence and answers at corresponding completed prefixes and fixed worker/replay references; incomplete control states are not compared as completed answers |
| Runtime integrity | Hot reload, errors, timeouts, ownership cleanup, version guards and bounded fallback work correctly |
| Reliable R execution | All six R core runs finish required work and deliver correct complete answers within 16 calls and five/240-second bounds |
| Measured runtime benefit | At least 20% lower mean penalized comparison cost on the fixed six-pair matrix, with no scenario-level increase; successful-pair timing ratios and control failures reported separately |
| Alternative correctness | Exact eligible alternatives on declared complete authored inventories; bound-hit/unknown states truthful; corruption controls rejected |
| Recovery correctness | Clarification-only withdrawal restores the remaining supported interpretation; original-source withdrawal prevents resurrection; same-message unrelated facts and valid support paths survive |
| Delivered S lifecycle | Both locked journeys complete required prefixes, correction/recovery and current answer delivery within their 24-call/five/240-second limits |
| Native integrity/regression | Support grouping, PLN dependency withdrawal, parity, replay/restart/rebuild and unchanged model/component controls verified |
| Independent evidence | Actual review counts and exposure remain truthful; no new generalization/calibration claim without reviewed data |

Keep representation fidelity, semantic correctness, useful delivery and process completion as separate measurements. A pending recovery, a complete but wrong snapshot, or an all-abstaining policy cannot pass a case requiring a recovered interpretation. A correct unknown may satisfy a deliberately unresolved case.

Report exact failures and unavailable evidence. Missing annotations cannot excuse an implementation failure. Conversely, completed engineering repairs do not establish natural dialogue understanding, model-independent grounding or calibrated probabilities.

## 11. Independent review and research scope

Reuse the immutable 300-dialogue packet and existing 20-message/10-sequence pilot. Preserve packet hash `6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670`, splits, prefix blinding and immutable original labels. Verify the current coordinator entry point from the previous handoff; update only the affected alternative/revision projection supplement. Do not create another queue merely to report handoff again.

If actual reviews arrive, preserve provenance, disagreement, acceptable alternatives and completeness masks. Keep final material sealed and import it under a separately locked reviewed-data protocol. Do not contact reviewers, purchase work, or self-certify agent-authored labels. Zero reviews remains zero independent evidence.

UP/Re-DocRED exposure remains unchanged. Use source-level counts and the existing compatible component measures for regression; no new significance claim is needed for deliberately preserved outputs. Authored variants and timing repeats remain engineering evidence. Do not bootstrap prefixes, tokens or repeated executions as independent natural sources.

Calibration, selective commitment and independent graph/query utility remain `BLOCKED_ANNOTATION` until suitable reviewed data exist. Retain the declared narrow role mapping and reference constructions; this cycle does not add a word-sense disambiguator or broader discourse resolver.

## 12. Resources, verification and publication

Use the existing pinned local runtime, encoder, parser and verified model assets. Declare a new Cycle 17 output root and absolute windows before substantive jobs; expired Cycle 16 deadlines cannot be reused or reset. Retain ceilings of **16 GiB aggregate registered RSS**, **6 GiB new artifacts**, **at least 20 GiB free disk**, **five-second maximum retained sampling gaps**, **two inference threads**, **four hours neural/eight hours numerical**, and a twenty-minute verification/publication reserve. No new model fits or paid compute are admitted.

Use an available admitted filesystem without deleting shared assets or unrelated work. Record exact commands, revisions, configuration/asset hashes, workload counts, wall/CPU/RSS/disk, observed neural work, RPC and helper startup, reconstruction, retries and cleanup. Account for source edits/reporting outside experiment totals explicitly. Missing counters are unknown, not zero; $0 paid spend is not zero local cost.

Execute in this order:

1. Baseline reproduction, common instrumentation and cost attribution.
2. Bounded runtime repairs, semantic equivalence and readiness policy.
3. Alternative checker and contextual-revision treatment on development.
4. Commit frozen implementations, profiles, expectations, schedules, resource plan and selection.
5. Run exposed regression, worker acceptance, paired main matrix, S journeys and targeted faults.
6. Fresh-checkout reproduction, failure/cost reconciliation, reports and publication.

Create `docs/semantic-perception/cycle-17-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md` and machine-readable evidence for:

- B/R/S implementation, runtime, semantic-profile, asset, fixture, query and schedule locks.
- Correlated operation/RPC/helper timing, instrumentation scope and native equivalence.
- Cache/hot-reload/timeout/cleanup and batching/index consistency checks.
- Expected/actual candidate sets, exclusions, bounds and evaluator mutations.
- Observation/interpretation dependency transitions, remaining justifications and same-message preservation.
- Worker and actual-main native/fidelity/semantic/useful outcomes, prefix and completion timestamps.
- Paired raw timing/cost records, explicit control failures and R/S denominators.
- Replay, lost-ack, stale publication, restart/rebuild and PLN support receipts.
- Unchanged annotation handoff and actual reviewed counts.
- Resources, failures, artifact hashes and exact reproduction commands.

Keep private/licensed text, vectors, weights, reviewer details and journals outside Git. Publish permitted authored fixtures, numeric evidence and hashes. Preserve historical reports and all failed attempts.

Run the meaningful full test suite from a fresh detached checkout; 391 is the historical baseline count, not a target for test inflation. Verify worker/offline parity, active/current and historical queries, correction/recovery, hot reload, lost acknowledgement, stale work and restart/rebuild. Check unchanged model hashes/raw scores and one fresh/evicted inference path. Reused installation/assets do not constitute an independent installation.

Keep applicable `1e-10` raw-score and separate `1e-5` padding tolerances. Native parity exclusions remain transaction hashes and operational timing only; no role, alternative, source, support, dependency or scope difference may be hidden. Newly introduced contract fields require explicit comparison treatment, not blanket omission.

Post-freeze bug fixes require a new lock and affected rerun with original failures retained. Acceptance variants seen before the fix become exposed post-fix diagnostics; a new SHA does not restore sealed status. Do not rewrite expectations to match observed predictions or expand the frozen timing matrix after failure.

Push `research/semantic-perception` to verified `fork` without force. Verify local HEAD, remote Git and GitHub API SHAs agree; finish with a clean tree. Keep defaults and permanent promotion off. State whether R or S is retained for research, the exact scope each actually passed, remaining failures, review availability, costs and reproduction limitations.

**Definition of done:** the authorized repairs, bounded evaluations and publication are complete, with truthful gate outcomes. The functional target is an agent that delivers the demonstrated contextual propositions within budget and revises interpretations without losing an observation still supported by active evidence.

## 13. Pinned sources

These references identify the verified starting implementation. Proposed Cycle 17 records/status fields are design requirements; adapt them to the existing native contracts and document the resulting API.

[results]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/docs/semantic-perception/cycle-16-results.md
[reproduction]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/docs/semantic-perception/cycle-16-reproduction.md
[costs]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/docs/semantic-perception/cycle-16-costs.json
[main-results]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/docs/semantic-perception/cycle-16-main-results.json
[checker]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/experiments/semantic/cycle16_check.py
[verification]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/experiments/semantic/cycle16_verify.py
[service]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/perception/atom_service.py
[main]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/iter.metta
[utils-metta]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/utils.metta
[utils-python]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/utils.py
[pipeline]: https://github.com/machieke/iter/blob/b689a644f3d8c4fbc81f84c0718304e6ce550924/perception/atom_pipeline.py
