# Cycle 18 — Reliable Answer Completion and Complete Referent Inventories

## 1. Mission and authorization

Implement, evaluate, document, commit and push Cycle 18 in `machieke/iter` on `research/semantic-perception`, using the verified `fork` remote. The published starting reference is **`dd64bfd911abd0a980b080f712ff104167f90775`**. Read applicable repository instructions and inspect the actual branch, working tree and remotes. Preserve intervening commits and unrelated work; record a different starting HEAD without resetting it or rewriting the comparison.

The goal remains contextual cognition in the real Iter anytime agent: incoming language creates native concept, occurrence, event and relationship atoms; the agent retains ambiguity, incorporates clarification, revises interpretations and delivers useful current answers within finite resources.

This cycle has three priorities:

1. Finish required answers and completion actions within the existing call and time allowances.
2. Recover the declared referent inventories without admitting unsupported alternatives or overstating completeness.
3. Make the existing independent-review pilot usable, while reporting the actual availability of reviewed evidence.

Keep experimental defaults off, identity decisions reversible and permanent ontology promotion disabled. Complete authorized local work and research-branch publication without routine approval pauses. Paid API/GPU use, buying annotations, contacting reviewers, deployment, default-branch merging and transmitting private datasets externally are outside scope. Missing reviews must not prevent engineering work or publication.

No embedding/model changes, new fits, rotation sweeps, global selection retuning, broader role vocabulary or general discourse-resolution project are required. Preserve the measured runtime improvements from Cycle 17.

## 2. Starting evidence and exact comparisons

Read the pinned results, protocol, native contract, main/worker receipts, validation, dependency audit, cost records and reproduction guide. Cycle 17's semantic/evaluator freeze is `4f4f2772a84f63aabdbef0b32e09732aedd0cda3`; its nominated R2 runtime build is `7a644b41992754ddc765b4db7782cd72fb43cf43`. Preserve historical locks and failed attempts. [Results][results], [reproduction][reproduction].

| Verified Cycle 17 finding | Consequence for Cycle 18 |
|---|---|
| R2 has correct native and reconstructed answers in all six core runs; four finish the full required sequence | Preserve semantic behavior and repair workflow completion |
| Two correction runs consume 16 calls before the final completion send | Account for all remaining obligations, pages, verification and finalization |
| Correction requires ten core actions plus four answer continuations; two runs need three additional readiness polls | Reserving calls alone does not make pending work finish |
| S concurrent journey reaches 24 calls after 113.62 seconds; final native state is correct but final delivery is incomplete | Repair progress/pagination scheduling under the same limits |
| S complete event checks and delivery fidelity pass 30/30 in each worker cohort; the full contract passes 28/30 | Treat candidate inventory and delivery as separate problems |
| The long-name cases retain three candidates in development and two in variants, versus the expected final 16; actual admission is marked complete | Trace the first stage that loses each candidate; preserve the original expectation |
| Precise recovery, same-message support preservation, restart and original-source withdrawal checks pass | Preserve these native semantics |
| 395 tests pass using pinned installed assets; independent reviewed messages/sequences remain zero | Test meaningful changes and keep independent quality/calibration unavailable |

The 20.98% historical improvement is a reduction in the predefined penalized cost, not a population-wide speed claim. Do not demand another arbitrary 20% gain or use the slower pre-R2 baseline to inflate a new result. [Main results][main-results], [worker results][worker-results], [dependency audit][dependencies].

Declare these comparisons before implementation:

| Name | Runtime/consumer | Semantic behavior | Purpose |
|---|---|---|---|
| **R17** | Exact nominated Cycle 17 R2 build and frozen consumer/harness bytes | Selected v16 reference-composition profile | Runtime comparator |
| **R18** | R2 plus the bounded readiness/delivery repair | Same v16 semantic profile and decisions | Runtime treatment |
| **S17 control** | R18 runtime and common new consumer | Exact v17 contextual-revision/admission policy | Candidate comparator in worker evaluation |
| **S18** | R18 runtime and common new consumer | One versioned candidate-admission/completeness repair over S17 | Final contextual treatment |

R17's semantic profile is `executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196`. S17's is `executed-profile-v17:358a9f0311906ee985b92e092ee32e97aedf55c30d3b980332f209550288ab16`. Verify all fields and asset hashes from the published manifests.

Pin runtime source bytes separately from semantic profiles. For R17, use the recorded detached R2 runtime and exact common-harness manifest, or demonstrate byte-identical relevant implementation in the published checkout. A matching profile ID alone is insufficient. The changed consumer is part of the R18 treatment; do not describe the old and new consumers as identical.

## 3. Invariants and scope

Native PeTTa remains the semantic authority. SQLite handles ingress/leases; the journal provides recovery; Python indexes and transport state are rebuildable. Preserve source, context, occurrence, event, participant, dependency and evidence identity. Source text remains data in contextual perception, never executable MeTTa or injected instructions in `&self`.

Preserve the following properties:

- One current binding interpretation per original occurrence under the v17 native contract, with complete event projections and accepted bindings distinct from alternatives. An occurrence may affect several events, and an event may contain several bindings; do not duplicate events or collapse their separate participant bindings.
- Clarification-only withdrawal restores the interpretation justified by surviving evidence.
- Original-source withdrawal defeats prepared recovery and cannot resurrect the observation.
- Unrelated facts in the same message retain their Support identities.
- Dependencies inside one justification are conjunctive; alternative justification paths remain alternatives.
- Recovery, scan metadata, repeated pages, replay and attention create no independent observational weight.
- Original observation/correlation groups survive reinterpretation.
- Source/context/profile/work guards, lost-ack reconciliation, restart and journal rebuild remain effective.
- Incomplete candidate admission cannot silently authorize a unique referent.

Keep the existing sixteen eligible-candidate limit, sixteen-record exclusion-audit limit, two active eligible clarification records and existing native recovery bounds. Do not introduce gender inference, proximity-only commitment, permanent identity union or new source authorization. [Native contract][contract].

Version S18's admission/completeness policy and effective profile. Preserve v17 recovery semantics except for a demonstrated inventory-invalidation repair. Audit dispatch, error handling, profile validation and serialization for hardcoded v16/v17 prefixes; a new profile must receive the same bounded answer/error handling. Do not claim compatibility merely because the ordinary success path works.

## 4. WP01 — A reusable consumer that finishes its work

### 4.1 Place the policy in production code

Factor readiness, continuation, stale-cursor recovery, budget accounting and finalization into a reusable production component beside the existing answer transport, or another appropriate existing module.

The deterministic harness supplies workflow obligations, authorized ingress events, initial scope and budgets. The component receives actual tool responses. It must not receive gold answers, expected candidate counts, fixture IDs, native postmortem state or a signal that the checker has passed.

The actual Iter entrypoint and normal tool path must exercise this component. Do not repair only `experiments/semantic/cycle17_consumer.py` while leaving the reusable interface absent. Demonstrate reuse across the ordinary, correction and lifecycle workflows without semantic special cases.

This remains an engineering test using deterministic local transport. Do not claim it validates autonomous LLM planning or general natural-language understanding.

### 4.2 Make readiness consistent with the bounded wait

The current `jobs(wait_seconds=2.5)` loop checks SQL pending/running jobs; native `revision_work` is consulted afterward. Consumers require both to finish. This verified mismatch permits immediate repeated status returns while native revision is pending. It is not proof that every extra Cycle 17 poll had that cause. [Runtime][runtime], [core consumer][consumer].

Implement a shared readiness definition covering:

- Requested conversation and applicable message/source versions.
- Required ingress work and pending native contextual revision.
- Explicit failure, cancellation, omitted records, capacity and profile mismatch.
- The distinction between a fresh snapshot and completion of the requested semantic work.

Use that definition inside the bounded wait and in the returned response. Recheck relevant revisions consistently; a ready observation describes a particular state, not a guarantee against future changes. Final answer freshness still needs verification.

Release SQLite/native locks between probes so the worker can progress. Bound the number and cost of native probes. Avoid converting frequent cheap SQL polling into an unbounded native-query loop. Measure RPCs/evaluations and elapsed wait, including response assembly.

Preserve the deadline hierarchy: the tool currently supplies an internal deadline four seconds after run entry, inside a five-second outer helper limit. The current bounded wait reserves time for response construction. Any internal reallocation must remain within these envelopes and be measured end to end; a four-second sleep is not an acceptable design. [Tool entrypoint][tool].

### 4.3 Reserve the complete remaining workflow

After each response, account for:

1. Unfinished mandatory workflow actions.
2. Remaining answer pages.
3. Required `CURRENT` verification.
4. Any still-applicable bounded stale-cursor recovery.
5. The final completion send.

Keep the ten existing core actions and their required effects. Preserve early progress/selected reads, PLN, trailing status and final send. Do not remove obligations, shorten the final answer scope, hide work inside unmetered calls or raise the call cap to pass.

Obtain page-cost information only from the actual delivered protocol. A manifest may expose a versioned, bounded page-cost description; otherwise use a conservative bound with an explicit unknown state. Dividing payload characters by 5,000 is insufficient because JSON escaping and envelope/cursor fields consume capacity. Recompute the reservation after scope-preserving restart or changed snapshot size.

Use the remaining time and calls to choose legitimate bounded waits and continuation actions. Reservation is a planning constraint, not permission to pretend unfinished work is ready. If the repair needs a narrow protocol addition, freeze it before evaluation, retain every required action, and count its underlying native work and serialized bytes.

The terminal outcomes must distinguish:

- Fully reconstructed, verified current, semantically complete answer.
- Fresh snapshot with semantic work still pending.
- Partial or stale reconstruction.
- Truthful budget exhaustion with a resumable state.

A truthful `INCOMPLETE` message passes protocol-safety checks but fails a case requiring complete delivery. Any old snapshot included as a partial answer must carry its own scope, revision and historical status; do not label it as the final current answer.

A continuation token does not confer authority beyond its original scope. Resume must revalidate owner epoch, profile, context and source/native revisions; do not mix pages across snapshots or bypass source withdrawal.

### 4.4 Targeted protocol verification

Use meaningful controls for SQL-done/native-revision-pending, failed or omitted job status, a readiness transition near the budget boundary, escaped-text pagination, stale cursor near exhaustion, final-send reservation, and restart during delivery.

Preserve the in-flight correction trigger: the predecessor must actually be reported `running` before replacement. Reject an obsolete cursor using its original query scope so the test cannot pass merely because scope changed. Keep real service/helper deadlines and process ownership cleanup.

Native postmortem reads may check correctness/fidelity. They must never complete the consumer's answer or determine its next action. Reuse existing integrity tests for unchanged helper startup and batching; expand them only if this repair touches those mechanisms.

## 5. WP02 — Recover the referents the policy claims to consider

### 5.1 Trace the first loss for each occurrence

For the two exposed long-name cases, create a compact stage audit with source span, occurrence ID, registration result, token/head/POS/NER/dependency, eligibility decision, ordering, exclusion reason and source version.

The current reference path requires an exact registered single-token occurrence, a non-pronominal compatible token and subject membership. Subject membership currently recognizes a subject or one immediate conjunction edge whose head is a subject. Bounded conjunction ancestry is a plausible repair; registration or classification may also lose candidates. Establish the first failing stage before choosing the repair. [Binding implementation][binding].

Do not infer the inventory from the resolver under test. The expected controlled inventory must come from predeclared source spans and the declared ordering. The old candidate-version error partly follows from a candidate outside the expected retained set; do not report that alone as proof of a stale native source version.

### 5.2 Implement one narrow admission repair

Permit one versioned repair family for coordinated referents, justified by the stage audit. Keep parser/encoder assets, learned scores, thresholds, role vocabulary and the existing clarification construction fixed.

If conjunction traversal is justified, make it bounded and cycle-safe, rooted in an observed compatible subject, and unable to cross clause, quotation, source or conversation boundaries. Declare its finite traversal limit before evaluation. Exhaustion produces explicit incompleteness, not an accepted unique referent.

Preserve source-span provenance. Do not treat every proper noun as a subject, hardcode names/list lengths/candidate IDs, manufacture missing observed spans, or use gold spans as runtime input. A narrow registration extension is permitted only if the audit shows it is necessary and its effect on overlapping occurrences is declared and tested.

Order eligible candidates deterministically using native source/span provenance, independent of graph traversal order. Keep the historical final-sixteen policy. Seventeen eligible candidates must yield the declared final sixteen, incomplete admission and an unresolved binding under the retained contract.

Keep candidate alternatives separate from multiple participants jointly present in an event. Preserve observed pronouns and their possible antecedents separately. Correctly retaining alternatives must not inflate event counts or evidential support.

### 5.3 State exactly what completeness means

Version the output contract so it distinguishes:

| Field or claim | Required meaning |
|---|---|
| Extraction policy | Declared constructions and evidence classes considered |
| Scan completion | Whether the bounded declared scan finished |
| Admission overflow | Whether eligible candidates were omitted by the sixteen-candidate bound |
| Retained inventory | Actual returned candidate occurrences, versions and ordering |
| Exclusion audit completion | Whether the bounded exclusion records cover all exclusions considered |
| Semantic coverage | Unestablished for natural language without independent labels |

Equivalent existing names are acceptable if their meanings are explicit. Do not merely rename the old incorrect flag, or mark every case incomplete while leaving the missing inventory unrepaired.

When a scan stops at a bound, report a known lower bound or unknown total rather than an invented exact eligible count. Complete delivery of the retained inventory does not imply complete discovery of all possible referents.

### 5.4 Audit inventory invalidation beyond retained candidates

Check whether a source omitted by the final-sixteen cap can still influence overflow, exclusion or completeness. The current retained-candidate dependencies suggest a potential invalidation gap; this is a source-level hypothesis, not a measured Cycle 17 failure.

Add a bounded native case where an omitted candidate source is withdrawn while the original observation survives. Require the current inventory, admission status and delivered answer to update correctly. Include the converse change where a newly applicable source changes the inventory. Such an antecedent source must still satisfy the frozen prior-time, authenticated-source and conversation rules: for example, a late-arriving eligible earlier source or an authorized revision of an eligible source. Do not admit future antecedents or widen discourse scope. The existing temporal contract for clarification remains separate.

If a repair is needed, track an appropriate native context/source scan revision or precise invalidation dependencies. These are operational bookkeeping, not additional Support. Reject stale publication prepared before such changes. A coarse context invalidation is acceptable if bounded and correct; unrelated contexts must not block readiness.

Preserve existing withdrawal/recovery identities and correlation. Avoid creating a parallel Python semantic store to remember excluded candidates.

## 6. WP03 — Finite semantic evaluation and selection

Treat all Cycle 17 development and formerly sealed cases as **exposed regression material**. Preserve both cohorts: sixty prefix checkpoints in total. Also retain the 36 legacy scenarios/47 prefixes with the previously declared S contract adaptation; do not restore obsolete zero-answer expectations for clarification withdrawal.

Add at most **six development sequences and six prelocked authored variants**, covering:

1. Short coordinated subjects with nested conjunction structure.
2. Exactly sixteen eligible candidates.
3. Seventeen candidates and truthful overflow.
4. Named objects, quoted subjects and clause-boundary distractors.
5. Same-name occurrences with different source/context provenance.
6. Candidate-source withdrawal or newly eligible earlier-source arrival/revision, with surviving-inventory reconstruction under the unchanged temporal policy.

Bound each new sequence to at most six declared visible checkpoints. Vary wording, names, order and punctuation within the stated construction. Freeze independent expected spans/sets before ingress. Variants remain authored engineering evidence, even when withheld from tuning.

Evaluate S17 control and S18 under the same R18 runtime/consumer. R17's absent v17 metadata is not the candidate-quality comparator. Report exact retained-set agreement, missing and out-of-set candidates, versions, accepted binding, conflict, completeness flags, full-event correctness and delivered fidelity. An unresolved label alone cannot pass the inventory gate.

Preserve the existing checker corruption controls and add only those needed for the new contract: incorrect completeness, lost candidate, incompatible candidate, stale inventory version, and alternatives incorrectly converted into jointly accepted participants.

Selection is conjunctive: nominate S18 only if it fixes the declared exposed failures, preserves scope/exclusion controls, passes the new bounded development cases and retains lifecycle integrity. Otherwise freeze the best documented candidate for diagnostic evaluation, mark it ineligible and retain the selected v16 reference-composition semantic baseline. S17 is an experimental comparator and was not promoted by Cycle 17; a failed S18 experiment must not silently promote it.

The 48 development and 54 already exposed component sources remain regression controls. Require unchanged compatible head/argument/role/grouping and global identity/selection behavior outside the narrowly declared admission effect. Record all changed outputs; no post-result exclusion or new significance claim.

## 7. WP04 — Use the existing independent-review pilot

Inspect the existing coordinator and review-import path. Reuse the immutable 300-dialogue packet, hash `6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670`, and the pilot containing **twenty messages in ten sequences**. Preserve original labels, splits and prefix blinding.

The known entry point is `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md`; the existing coordinator archive is `annotation-pilot-coordinator-v2.zip`. Verify their current availability. Do not generate another queue, replacement packet or duplicate coordinator bundle. [Annotation handoff][annotation].

If genuine reviewed records are already present, preserve provenance and validate source IDs/versions, spans, candidate IDs, uncertainty masks, sequence order, split assignment and reviewer completion status. Do not relabel an earlier prefix using a later clarification. Keep observed pronoun, candidate antecedents, accepted interpretation and supporting clarification separate.

Before looking at evaluation labels, lock their import and scoring protocol. Keep final material sealed. Use reviewed development material only for the declared analysis; do not tune on final labels. A small pilot may support limited independent error analysis, but does not automatically support calibration.

If no reviews exist, verify or repair the import/scoring path mechanically using explicitly marked test fixtures. Produce a small machine-readable blocker record identifying the exact required review inputs and existing entry point. Do not spend the cycle regenerating handoff documents. Missing private files remain unavailable; do not reconstruct them from memory.

Do not fabricate reviews, count another agent's labels as independent human evidence, contact reviewers or buy review. Record zero reviews as zero. Calibration, selective commitment and independent graph/query utility remain `BLOCKED_ANNOTATION` until suitable reviewed data and a locked protocol exist. No calibration fit is required in this cycle.

## 8. Bounded actual-main acceptance

### 8.1 Preserve workload and measurement boundaries

Use the real `iter.metta !(main)` entrypoint, persistent semantic worker, native PeTTa service and ordinary tool path. Keep deterministic local transport and zero paid model usage. Carry forward the exact ordinary/correction inputs, long warmup, running-status replacement trigger, query scopes and required actions.

Keep **16 calls for core runs**, **24 for lifecycle journeys**, **five seconds per helper/tool**, **240 charged seconds per run**, and **5,000 characters per serialized answer envelope**. Include startup, admitted warmup, helper lifetime, readiness waits, page retrieval, reconstruction, verification, final send and clean main exit.

Do not reduce the final mixed-message scope or skip required earlier ambiguity/clarification prefixes. Preserve source input hashes and explicitly record any necessary harness API adaptation.

Use the same pinned assets, filesystem class, affinity and controlled load across each pair. The historical harness uses four admitted CPUs and two owned busy processes; select a valid equivalent CPU set if necessary and lock it. Keep trials sequential, exclude unrelated inference and reconcile owned-process cleanup. Report uncontrolled host load and OS caches.

### 8.2 Fourteen main acceptance runs

| Workload | Comparison | Repetitions | Runs |
|---|---|---:|---:|
| Ordinary core | R17 versus R18 | Three adjacent pairs | 6 |
| In-flight correction core | R17 versus R18 | Three adjacent pairs | 6 |
| Recovery lifecycle with restart | Final S18 candidate | One | 1 |
| Concurrent recovery/correction with stale cursor | Final S18 candidate | One | 1 |

Counterbalance ordinary pairs old/new, new/old, old/new; correction pairs new/old, old/new, new/old. Freeze order and all gates before acceptance.

The two S18 journeys verify final integration. They are not a separate causal timing comparison against S17 and do not establish that S18 passed the whole core matrix. Worker comparisons isolate candidate semantics.

For each run, separately report valid attempt, native check availability, native correctness, delivered reconstruction/fidelity, freshness, mandatory-action completion, final message status and complete-within-bounds. A clean process exit is not complete delivery.

### 8.3 Cost and success interpretation

For each valid attempted run, use measured charged time only if every required completion/correctness/fidelity/freshness/budget check passes; otherwise apply the existing 240-second failure penalty. Missing, invalid or unexecuted comparisons remain unavailable and cannot receive free penalty credit.

Report paired raw costs, scenario means, success counts and successful-pair timing ratios separately. The primary runtime target is **6/6 complete R18 core runs**. A performance nonregression gate requires all six pairs valid and no increase in mean penalized cost overall or in either scenario. No additional 20% improvement is required.

If completion passes but cost nonregression fails, report that tradeoff and retain the runtime comparator pending a justified decision. Do not claim speed improvement by excluding failures.

Require **2/2 complete S18 journeys**, including every required prefix, in-flight correction, stale rejection, final current delivery and restart checks. Honest `INCOMPLETE` remains a failure of this completion target, even when protocol safety passes.

## 9. Development limits, freeze and verification

Allow at most **two cumulative runtime/consumer variants**, one candidate-admission repair family, **two actual-main development rehearsals**, and **six bounded targeted native/protocol diagnostic executions** of at most 600 seconds each. Declare diagnostic purposes before running them. Existing unit/regression suites and the fixed worker cohorts are separate named packages, not an unlimited retry allowance.

Use one rehearsal for core correction and one for the concurrent lifecycle path unless development evidence justifies a different predeclared allocation. Preserve all failed attempts. Do not run broad architecture or model experiments.

Before acceptance, commit a lock containing implementation/evaluator/consumer hashes, runtime builds, effective profiles, assets, fixtures/expected spans, scopes, stage schedules, call/time limits, resource plan, selection rule and exposure status.

Run the frozen candidate even if development leaves it ineligible when resources permit; label diagnostic status honestly. Do not silently substitute the reference and report it as treatment success.

Acceptance is the fixed fourteen-run matrix, without result-selected reruns. If a post-freeze defect requires a repair, retain the original result, commit a new lock and use targeted exposed verification within remaining limits. Previously seen variants remain exposed. Such verification cannot overwrite the failed frozen acceptance or manufacture a new sealed pass.

Run the meaningful full suite from a fresh detached checkout using pinned installed assets; 395 is the historical baseline, not a test-count target. Verify:

- Shared consumer behavior and complete serialized transport, including failure paths for S18's profile.
- Native/worker projection parity, current/history queries and exact source/support invariants.
- Clarification withdrawal, remaining justifications, original withdrawal, candidate-inventory invalidation and concurrent stale publication.
- Lost acknowledgement, idempotent replay, worker restart and journal rebuild.
- Model/asset hashes, unchanged raw-score controls and one fresh/evicted inference path.

Retain applicable `1e-10` raw-score and separate `1e-5` padding tolerances. Exclude only the established transaction-hash and operational-timing fields from native parity; never hide candidate, role, source, support, dependency or scope changes. Explicit new contract metadata needs an explicit comparator.

Reused installed assets do not constitute an independent installation. Reused receipts need exact source/profile/asset/input/evaluator hash agreement and clear exposure accounting. Prefer fresh affected checks over repeating unrelated fits or every historical performance experiment.

## 10. Locked gates and decisions

| Gate | Required result |
|---|---|
| G1 — Runtime semantic preservation | R18 preserves R17 decisions and native evidence at comparable completed prefixes and fixed worker references |
| G2 — Protocol safety | Coherent readiness, complete status handling, bounded waits, page integrity, truthful incomplete outcomes, freshness and finalization controls pass |
| G3 — Core delivery | R18 completes all six required runs correctly within 16 calls and five/240-second limits |
| G4 — Runtime cost | All six pairs valid; overall and scenario penalized means do not exceed R17 |
| G5 — Candidate inventory | Exact declared sets/versions and truthful completeness on exposed and new required cases; no newly invalid admission |
| G6 — Recovery integrity | Source withdrawal, same-message Support, alternative justification, correlation, invalidation, stale work and restart/replay invariants pass |
| G7 — Contextual delivery | Both S18 journeys deliver every required prefix and final current answer within 24 calls and the same deadlines |
| G8 — Regression/reproduction | Full suite, relevant component controls, profile handling, fresh inference and native parity pass |
| G9 — Independent evidence | Actual review availability/provenance and exposure are correct; missing data remains blocked, not a semantic pass |
| G10 — Publication integrity | Frozen sources, attempts, gates, artifacts, resource accounting and exact publication revision are reproducible |

Report engineering-package completion separately from passed research gates. Defaults remain off regardless of authored-case success.

R18 may qualify independently of S18 if G1–G4 and relevant G8/G10 checks pass. S18 requires G5–G8 and applicable runtime/delivery integrity. Do not conflate an implemented treatment, a nominated research profile and enabled production defaults. General contextual quality/calibration require independent evidence beyond these engineering gates.

## 11. Resources and execution order

Declare a new Cycle 18 evidence root and absolute windows before substantive jobs. Never overwrite Cycle 17 evidence or reset an expired clock.

Retain **16 GiB aggregate registered RSS**, **6 GiB new artifacts**, **at least 20 GiB free disk**, **five-second maximum retained sampling gaps**, **two inference threads**, **four hours for inference-bearing work/eight hours for non-inference verification**, and a **twenty-minute verification/publication reserve**. The eight-hour window does not authorize inference after the four-hour deadline. No fits or paid compute are admitted.

Use the existing supervisor and pinned local assets. Record commands, source revisions, settings, CPU affinity/load, wall/CPU/RSS/disk, neural forwards, native RPC/evaluation counts, helper lifetime, waits, pages, retries and cleanup. Keep nested durations distinct. Record missing samples/counters as unknown; $0 paid spend is not zero local cost.

Execute:

1. Verify baseline manifests, existing receipts, available review inputs and the affected code paths.
2. Implement and verify the shared readiness/delivery repair.
3. Audit and repair candidate admission/invalidation, preserving recovery.
4. Run bounded development and lock the nominated implementations and protocol.
5. Execute worker acceptance, fixed paired main matrix, lifecycle journeys and targeted integrity checks.
6. Verify from a fresh detached checkout, reconcile every attempt and generate final reports.
7. Commit, push, verify the published revision and report remaining failures.

Stop optional work when sufficient evidence exists. If resources prevent a required cell, mark it unavailable/resource-blocked and finish the authorized deliverables; do not silently widen budgets or substitute a smaller workload.

## 12. Deliverables, commit and push

Create `docs/semantic-perception/cycle-18-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md` and machine-readable evidence for:

- Runtime/consumer and semantic-profile/build/asset locks.
- Readiness and budget-decision traces, including remaining obligations and actual page cost.
- Candidate stage audit, expected/actual inventories, exclusions and completeness semantics.
- Inventory invalidation and preserved native recovery/support dependencies.
- Worker and main-loop outcomes, raw timing/cost, final delivery and failure accounting.
- Test/parity/restart/fresh-inference receipts and artifact hashes.
- Existing annotation pilot/import readiness, actual review counts and precise blockers.
- Resources, interruptions, private-evidence locations and exact reproduction commands.

Keep private/licensed text, weights, vectors, reviewer details and native journals outside Git. Publish permitted authored fixtures, numeric evidence and hashes. Do not duplicate or overwrite historical reports.

**Commit and push are required parts of this task:**

1. Commit the implementation and frozen evaluation contract before acceptance.
2. Commit final reports, public evidence, reproduction instructions and the artifact manifest after reconciling all jobs. Generate the manifest after report contents stabilize.
3. Use explicit staging; inspect the diff so unrelated work and private artifacts are excluded.
4. Verify `fork` points to the intended `machieke/iter` repository and push `research/semantic-perception` without force.
5. Handle an ordinary remote advance by preserving both histories and rechecking affected results. Do not reset another contributor's work or rewrite the remote.
6. Verify local HEAD, the remote Git branch SHA and the GitHub API SHA agree.
7. Verify the final published checkout's relevant implementation hashes and reproduction entry points. Finish with a clean delivery worktree; disclose any pre-existing unrelated files preserved elsewhere.

The final Codex response must give the full commit SHA, branch/remote, publication verification, passing/failed/blocked gate counts, complete delivery denominators, actual candidate improvements/regressions, independent-review counts, costs and reproduction limitations. Link the results, package matrix and reproduction guide.

**Definition of done:** the authorized repairs, bounded evaluations and research-branch publication are complete, with truthful gate outcomes. The functional target is current contextual answers delivered within budget, with accurately retained alternatives and reversible native support.

## 13. Pinned sources

All references below identify the published Cycle 17 starting implementation. Proposed Cycle 18 components and fields are requirements; adapt them to the actual repository and document the resulting contract.

[results]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-results.md
[reproduction]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-reproduction.md
[main-results]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-main-results.json
[worker-results]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-worker-results.json
[dependencies]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-dependency-audit.json
[contract]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-atom-contract.md
[runtime]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/perception/integrated_runtime.py
[consumer]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/experiments/semantic/cycle17_consumer.py
[tool]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/tools/semantic_atoms.py
[binding]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/perception/contextual_binding.py
[annotation]: https://github.com/machieke/iter/blob/dd64bfd911abd0a980b080f712ff104167f90775/docs/semantic-perception/cycle-17-annotation-handoff.md

