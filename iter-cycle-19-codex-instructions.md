# Cycle 19 — Native Reference Resolution and Complete Contextual Delivery

## 1. Execute this assignment

**Implement, evaluate, verify, document, commit and push Cycle 19.** Reading this file and summarizing its contents are preparation. Complete the authorized work and return an execution report with the published commit and actual evidence.

Repository: `machieke/iter`. Delivery branch: `research/semantic-perception`. Publication remote: verified `fork`. Published starting reference: **`d95d88c130f97dd83752f21feb8854f7f35b5b5f`**.

Read applicable repository instructions and inspect the actual HEAD, working tree and remotes. Preserve intervening commits and unrelated work. If the branch has advanced, record the starting revision and retain the pinned comparisons; do not reset another contributor's work.

The goal remains native contextual cognition: messages create concept, occurrence, referent, event and relationship atoms that Iter can use, clarify, revise and deliver within a finite budget.

Priorities:

1. Unify native reference resolution across initial interpretation, clarification and recovery.
2. Repair the handoff between channel submission, actual admission and semantic readiness.
3. Diagnose the withdrawal timeout after accumulated history and verify the full affected workload.
4. Complete the previously interrupted semantic evaluation without hiding failed transitions.

Keep experimental defaults off, identity decisions reversible and permanent ontology promotion disabled. Continue through authorized local work and research-branch publication without routine approval pauses. Failed research gates are valid outcomes: finish the bounded evaluation, reports and publication.

Paid API/GPU use, buying annotations, contacting reviewers, deployment, default-branch merging and external transmission of private datasets are outside scope. No embedding/model changes, new fits, rotation sweeps, global selection retuning, role-vocabulary expansion or general scheduler rewrite is required.

## 2. Pinned evidence and comparison design

Read Cycle 18's results, architecture/native contracts, main and worker receipts, variant-failure audit, cohort accounting, validation and reproduction guide.

The Cycle 18 implementation/evaluator freeze is `c168f167c8e229e222ea2f87c477fd0002346336`. Its final R18 production bytes are pinned at `ed1c46c3548ff64415d3875f3815d503f4a4cb5b`. Use the exact runtime and common-harness manifests; a semantic profile alone does not identify a runtime. [Results][results], [reproduction][reproduction].

| Verified finding | Cycle 19 requirement |
|---|---|
| R18 completes 6/6 core workflows; R17/R2 completes 4/6 | Preserve demonstrated completion and all ten core actions |
| Ordinary mean cost rises 68.886 → 70.269 seconds; overall penalized cost falls 150.871 → 142.447 seconds | Preserve the failed historical cost gate; define the new objective prospectively |
| S18 completes 1/2 journeys; concurrent delivery stops honestly after 21 calls | Complete the final current answer under the existing limit |
| After twenty calls, four slots remain but three pages, verification and send require five | Preserve correct reservation and reclaim actual work/calls |
| Development exact inventories improve 5/15 → 15/15; exposed inventories improve 40/44 → 44/44 | Preserve admission policy and candidate coverage |
| Lena is admitted in a complete sixteen-candidate inventory but has only an occurrence-local native reference | Fix the admission-to-interpretation contract |
| Revision searches only for a role-head reference and raises on zero results | Distinguish missing reference type from conflicting identities |
| New variants record five completed checkpoints, one failure and eighteen unexecuted checkpoints | Run the complete affected cohort under a new lock |
| Combined historical execution times out on withdrawal after 37 correct checkpoints | Test accumulated native state, separately from split-cohort coverage |
| 403 tests pass; independent reviews remain zero | Verify meaningful changes and retain evidence limits |

The selected historical runtime remains R17/R2 because Cycle 18's frozen rule failed. The selected semantic fallback remains v16 reference-composition. R18 and S18 are experimental comparators, not silently promoted defaults.

Declare these arms:

| Arm | Runtime and intake policy | Semantics | Purpose |
|---|---|---|---|
| **R18 control** | Frozen Cycle 18 implementation and consumer | Selected v16 reference-composition | Experimental runtime comparator |
| **R19** | R18 plus bounded admission/handoff repair and any trace-justified semantics-preserving withdrawal repair | Same v16 decisions/profile | Runtime treatment |
| **S18 control** | Common R19 runtime | Frozen coordinated-referents-v18 admission and old reference-resolution path | Semantic comparator |
| **S19** | Common R19 runtime | S18 admission plus the shared native-reference contract | Final contextual treatment |

The v16 profile is `executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196`. S18's profile is `executed-profile-v18:e839c190fa593cea40674ccbf1adf026d4e8b64d2f211b4268eed7526f5968b3`. Verify fields/assets from the locks. Version S19's reference contract and profile; keep admission revision 2 and its bounds unchanged.

Runtime, main-loop, consumer, native implementation, semantic profile and evaluator hashes must be recorded separately. Gate the new behavior explicitly; dispatch, error handling and serialization must recognize the new profile without bypassing existing limits.

## 3. Native invariants

PeTTa remains the semantic authority. SQLite handles ingress and leases; journals provide recovery; Python indexes and transport state are rebuildable. Preserve source, context, occurrence, participant, event, dependency and evidence identity.

Source text remains data in contextual perception. It must not become executable MeTTa or instructions inserted into `&self`.

Preserve occurrence-keyed bindings and complete event projections: one occurrence can affect several events, and one event can contain several bindings. Accepted participants, alternatives and jointly observed participants remain distinct.

Required invariants:

- Clarification-only withdrawal restores the interpretation supported by remaining evidence.
- Original-source withdrawal prevents resurrection, including against prepared recovery.
- Unrelated assertions in the same message retain their Support identities.
- Dependencies within one justification are conjunctive; alternative justification paths remain alternatives.
- Original observation and source-correlation groups survive reinterpretation.
- Scans, reference adapters, admission acknowledgements, repeated pages, replay and attention add no independent observational weight.
- Missing, conflicting, stale and capacity-limited reference states remain distinguishable.
- Incomplete candidate admission cannot authorize a unique referent.
- Source/context/profile/interpretation/work guards protect publication.
- Lost acknowledgements, replay, restart and journal rebuild remain idempotent.

Retain sixteen eligible candidates, sixteen exclusion-audit records, two eligible active clarification records and existing scan/recovery bounds. Keep prior-time eligibility, quotation restrictions and authenticated-source/conversation rules. No gender inference, proximity-only commitment, spelling-based entity merge or permanent equality is authorized.

## 4. WP01 — One native reference-resolution contract

### 4.1 Audit the incompatible paths

Trace occurrence registration, role projection, initial contextual binding, clarification and recovery.

The known failure is specific: the journal contains a valid `OCCURRENCE_LOCAL_ONLY` Reference for Lena and zero `ROLE_HEAD_ONLY` references. `contextual_revision.prepare()` queries only the latter and raises when the number of distinct results is not one. [Failure audit][variant-audit], [revision code][revision].

The initial `contextual_binding.reference()` has a separate hazard: it falls back to a deterministic local referent when role-head results are either zero or multiple. Copying that behavior into revision could conceal genuine conflicts. [Initial binding][binding].

Also preserve the intentional distinction between an exact occurrence-local referent and a role-local referent derived from a larger selected span. Different IDs do not automatically mean incompatible entities; they do not justify global equality either. The role assignment's actual provenance determines which projection applies. [Role projection][joint], [occurrence identity][lazy].

### 4.2 Implement a shared bounded resolver

Implement one production resolver used by S19 initial interpretation, clarification and recovery. Use the existing native representation where possible. Specify inputs, outcomes, limits and publication guards in the native contract.

Inputs should identify the exact occurrence, source/message version, conversation, active profile and relevant binding/role-assignment context. Resolve from native records, not surface spelling or an external semantic cache.

Apply a declared policy:

1. Verify the occurrence and its source/version/context are current and authorized.
2. Consider only applicable current mappings, with their reference type and assignment provenance.
3. Preserve a unique valid current role projection when one exists.
4. When that projection is absent, use the existing supported occurrence-local referent.
5. Deduplicate identical records without collapsing distinct incompatible mappings.
6. Treat genuinely conflicting current mappings explicitly; never hide them behind a local fallback.

A compatible role projection and an occurrence-local fallback may coexist without asserting that their IDs are globally equal. If several role mappings exist, narrow them only through declared current assignment/scope provenance. Arbitrary iteration order, newest-looking IDs and untyped queries over all `Reference` atoms are insufficient.

Existing Reference atoms can outlive the interpretation that created them. Source version alone may not distinguish same-version role reassignments. If current provenance cannot be established from existing records, add bounded native projection metadata or an active pointer tied to the relevant source/profile/assignment revision. It is operational metadata, not Support. Keep historical mappings queryable without presenting them as current.

Return explicit outcomes equivalent to:

- Resolved through a current role projection.
- Resolved through a supported occurrence-local referent.
- Missing/not yet materialized.
- Conflicting current mappings.
- Stale/withdrawn source or projection.
- Capacity/unsupported state.

The resolved result must carry the referent and the native dependencies/guards needed by publication. Missing and conflicting states must preserve the observation and expose the appropriate unresolved/pending condition. A valid local-only case must actually clarify successfully; avoiding an exception through permanent abstention does not pass.

Use the existing guarded native registration/identity path if a legitimate deferred occurrence needs materialization. A Python-computed identifier alone must not masquerade as an existing native referent. Do not fabricate a role-head assertion to satisfy an old lookup.

### 4.3 Preserve updates and projection

Use the same contract whenever the antecedent is projected into the current event. Retain the observed pronoun, selected occurrence, original participant, supporting clarification and original observation group separately.

Guard against source withdrawal, changed role assignment, new inventory revision, profile change and concurrent correction between resolution and publication. Re-resolve when relevant provenance changes; caches cannot certify current identity.

Preserve scoped provisional referents. No local-to-role adaptation creates a new independent observation, permanent union or globally grounded concept. Preserve exact participant IDs in previously supported cases unless a predeclared contract change is necessary and fully reported.

## 5. WP02 — Channel admission before semantic waiting

### 5.1 Make the states explicit

Separate these states in the production interface:

| State | Meaning |
|---|---|
| Submitted / awaiting admission | The caller placed a message on an authorized channel |
| Admitted | Normal ingress durably accepted the exact payload/source version |
| Semantic work pending | The accepted job is pending or running |
| Revision pending | Native contextual revision remains pending |
| Ready | Required work/version and coherent SQL/native readiness agree |

An acknowledgement must refer to the actual accepted payload/version. A requested message ID or the current contents of a mutable fixture file is insufficient. Admission does not prove semantic completion, and readiness does not replace final answer freshness.

Preserve the coherent readiness implementation, version checks, omitted-record handling, explicit cancellation/failure, bounded probes and lock release between probes.

### 5.2 Repair the verified phase handoff

The deterministic Cycle 18 path reads channels before `LLMLoop`. While processing the previous delivered prefix inside the completion handler, `Lifecycle.advance()` writes the next channel input. The returned `jobs` call then executes before the next channel intake. Waiting inside that synchronous tool cannot make the same loop receive the new input.

This ordering is verified in the main loop, controller and adapter. The claim that a repair will recover enough calls remains a hypothesis to test. [Main loop][main], [workflow][workflow], [adapter][adapter].

Trace submission, channel reception, validation/transformation, durable enqueue, admission acknowledgement, semantic readiness and answer delivery. Choose the smallest production scheduling/intake repair that closes this handoff through the normal channel path.

Requirements:

- Preserve authentication, scope, payload validation, deduplication, source versions and ordered input history.
- Preserve the exact input/metadata association; a later file update must not change an earlier message's provenance.
- Admit a lifecycle stage only after its required previous delivered prefix.
- Observe the predecessor actually `running` before the authorized in-flight replacement.
- Keep caller scheduling and production readiness independent of gold/checker/native postmortem state.
- Count every added channel/helper invocation, main-loop iteration, model/tool call and elapsed operation.
- Keep any new intake pass bounded; no unbounded re-entrant channel draining or starvation.
- Keep the ordinary path compatible when the new option is off.

Do not enqueue directly from the evaluator into SQLite/native state, pre-admit future messages, bypass transformations or hide an extra agent turn. An immediate `AWAITING_ADMISSION` response can save waiting time; by itself it still consumes a tool call. Passing the journey requires a measured improvement in actual admission/delivery scheduling.

### 5.3 Preserve delivery safety

Keep all ten core obligations, required lifecycle prefixes, final mixed-message scope, exact delivered page-cost accounting, original-scope stale-cursor rejection, snapshot separation, final current verification and final send.

Preserve the four-second internal tool deadline, five-second outer helper limit and 240-second charged run boundary. Account for startup and work outside internal timers. Preserve the 5,000-character serialized envelope cap and bounded page-cost calculation.

Retain truthful resumable `INCOMPLETE` outcomes. An earlier `CURRENT` receipt cannot certify a later unfinished snapshot. The reservation check correctly detected the Cycle 18 shortfall; removing it is not a completion repair.

Verify admission before intake, admission after intake during a handler, absent admission, wrong-version acknowledgement, duplicate submission, unrelated-context input, SQL-done/native-revision-pending, and near-budget in-flight correction/stale-page recovery.

## 6. WP03 — Withdrawal after accumulated native history

Treat the recorded withdrawal timeout separately from the reference-type failure. The original combined run stopped after 37 correct checkpoints. Separate cohorts supplied coverage, but did not prove that the accumulated-history workload completes. [Cohort accounting][cohort].

First inspect retained receipts and correlate the failing operation with source version, operation/transaction ID, native state and journal position. Distinguish:

- Dependency preparation and enumeration.
- RPC queue/lock waiting and native query execution.
- Validation/apply and journal acknowledgement.
- Client timeout, worker recovery and uncertain-commit reconciliation.

Repeated dependency scans in `invalidate`, per-Support removal and recovery scheduling are a plausible hotspot, not an established cause. Measure before choosing a repair. [Withdrawal implementation][lazy], [dependency operations][pipeline].

Use bounded diagnostics for the target withdrawal in a fresh state and after the exact accumulated prefix history. Reconstruct the genuine pre-withdrawal state; do not treat a post-timeout journal as pre-commit when the apply might have succeeded.

If justified, implement one narrow semantics-preserving repair, such as operation-local read reuse, removal of duplicated dependency traversal or bounded reconciliation. Preserve original per-RPC/per-checkpoint deadlines, atomic visibility and guards. Do not raise a timeout, drop dependencies, partially withdraw evidence without a declared visibility contract, or reset history to count the old failure as fixed.

An uncertain acknowledgement must be reconciled by transaction identity and native state. Never blindly repeat writes, count duplicate Support, or report complete withdrawal while affected current assertions remain visible. Explicit pending recovery is permitted only under the existing observable contract.

### Two frozen history confirmations

After the lock, run the complete original sixty-checkpoint combined history twice on S19, each from its declared clean starting root. Preserve the original order and all intentionally scheduled restart/rebuild steps. Preserve accumulated native/journal history within each run; add no extra reset, partition or restart around the formerly failing point.

Each confirmation retains the original checkpoint/native deadlines and a bounded supervised package allowance. At least one confirmation must explicitly verify original withdrawal, same-message unrelated Support, pending recovery and final current answers at the old failure boundary.

Both complete executions are required for the accumulated-history gate. If the historical timeout does not reproduce, state that fact and the remaining causal uncertainty. Passing the predeclared confirmations is bounded regression evidence; it does not prove that an unexplained historical failure was causally repaired.

## 7. WP04 — Complete evaluation and preserve failures

### 7.1 Compact native-reference matrix

Require real native checks for these six cases:

| Case | Expected behavior |
|---|---|
| Unique valid current role-head mapping | Preserve the existing participant and dependencies |
| Occurrence-local-only mapping | Clarify successfully to that scoped provisional referent |
| Local plus compatible role projection | Apply the declared policy without global equality |
| Conflicting current mappings | Explicit conflict; no silent local fallback |
| Same spelling in different sources/contexts | Use only the authorized occurrence |
| Withdrawal/restart after local-only clarification | Restore ambiguity or withdrawal correctly; replay is idempotent |

Include missing/stale identity and uncertain-publication checks through targeted faults. Use first/middle/last candidate contrasts where useful; position and spelling must not be implementation shortcuts.

Add at most six focused development sequences and six prelocked authored variants, each with at most five visible checkpoints. Freeze expected source spans, mappings and transitions before ingress. Expected outcomes must not call the resolver under test.

### 7.2 Required worker coverage

S19 must cover:

- All 24 Cycle 18 development checkpoints.
- All 24 affected Cycle 18 variant checkpoints.
- The 60 exposed historical checkpoints.
- The existing 47 legacy checkpoints with the declared clarification-withdrawal adaptation.
- The new bounded reference-contract cases and their locked variants.

Run S18 control and S19 under the common R19 runtime on the affected 24-checkpoint variant cohort and new reference-contract cases. Use preserved historical expectations/receipts for other compatible baseline comparisons; clearly distinguish reused evidence from fresh execution.

A completed frozen history confirmation may also supply S19's sixty-checkpoint historical worker coverage when inputs, profile, checker and execution contract match. Prefer this planned reuse over a redundant third execution. Keep sixty distinct coverage checkpoints separate from the two separately recorded confirmation attempts; both attempts still have to pass the history gate.

The old outcome remains five completed checkpoints, one failed checkpoint and eighteen unexecuted. Their published source definitions and failures are now exposed material; rerunning them does not create sealed or independent validation.

Report inventory-bearing checkpoint counts separately from sequence, source and prefix counts. Preserve complete candidate sets, source versions, accepted bindings, conflict/completeness metadata, whole-event correctness and native-to-delivered fidelity.

### 7.3 Continue independent cases without pretending a failed transition succeeded

Persist a failure record at the actual checkpoint. Mark its dependent suffix unavailable. Continue genuinely independent sequences within the frozen budget using a declared isolation policy.

Apply the same isolation to S18 control and S19. Count attempted, completed, failed, blocked-by-predecessor and unexecuted checkpoints separately. Do not replay a failed sequence silently or count overlapping checkpoints twice.

The dedicated combined-history confirmations are different: resetting their state would defeat the test. They must retain their exact accumulated history and fail honestly if a required transition fails.

Keep the 48-source development and 54-source exposed component controls. Reuse verified cached neural rows for unchanged computations where exact source/profile/asset/input/evaluator agreement permits it. Freshly execute affected native paths. Do not repeat unrelated fits or expand benchmark coverage.

## 8. Fifteen actual-main acceptance runs

Use the real `iter.metta !(main)` entrypoint, persistent semantic worker, native service and ordinary tool/channel paths. Deterministic local transport is sufficient; this does not evaluate autonomous LLM planning.

| Workload | Comparison | Runs |
|---|---|---:|
| Ordinary core | Frozen R18 versus R19, three paired repetitions | 6 |
| In-flight correction core | Frozen R18 versus R19, three paired repetitions | 6 |
| Inherited recovery/restart journey | Final S19 | 1 |
| Inherited concurrent recovery/correction journey | Final S19 | 1 |
| New occurrence-local clarification/withdrawal journey | Final S19 | 1 |

Freeze adjacent counterbalanced pairs: ordinary old/new, new/old, old/new; correction new/old, old/new, new/old. Keep inputs, admitted warmup, running-status trigger, scopes, required actions, pinned assets, filesystem class, affinity and controlled load matched. Use the same four admitted CPUs and two owned busy processes where available; record an equivalent valid CPU set before the lock.

Keep **16 calls for core runs**, **24 calls for each journey**, **five seconds per helper**, **240 charged seconds per run**, and **5,000 characters per serialized semantic answer envelope**. Include startup, intake, warmup, waiting, reconstruction, verification, final send and clean exit. Keep trials sequential and reconcile owned-process cleanup.

### New occurrence-local journey

Use a small authored introduction that supplies at least one admitted candidate with a valid occurrence-local reference and no applicable role-head projection before clarification. Confirm that coverage during development with the pinned parser/native evidence; candidate position alone is not proof.

Freeze the text, chosen occurrence, source versions, query scope, expected transitions and coverage check before acceptance. A separate observer audits the actual pre-clarification reference type. Its findings must not guide the controller, inject identity atoms or determine readiness.

Deliver:

1. The ambiguous original event and its eligible alternatives.
2. The successfully clarified event using the supported local referent.
3. Restored ambiguity after clarification withdrawal, with original observation/support provenance intact.

Scope the requested answers around that ambiguous/clarified/recovered event. Audit the introduction's candidate/reference coverage separately. Do not broaden role extraction or claim complete introductory-frame quality merely because all names entered the candidate inventory.

If the actual acceptance prefix fails to exercise the declared local-only path, coverage is unavailable/invalid and the new gate is unsatisfied. Do not replace the case or manufacture a role-head mapping.

Report **6/6 core**, **2/2 inherited journeys** and **1/1 new journey** separately. The three S19 journeys verify integration; they do not establish a causal S18-to-S19 lifecycle timing improvement.

## 9. Prospective qualification and cost reporting

Cycle 18's cost gate remains failed. This cycle adopts a different objective before execution:

**Functional research qualification requires correct, faithful, current, complete delivery and native integrity within the existing hard budgets. Paired performance and regressions are reported separately.**

Do not invent a 3–5% tolerance from the observed 2% ordinary increase, or claim that the user supplied a new latency SLO. No additional percentage speedup is required. Any performance superiority claim needs its own supporting comparison.

For valid attempted main runs, use measured charged time only when all required correctness/fidelity/freshness/completion/budget checks pass; otherwise use the existing 240-second penalty. Invalid or unexecuted comparisons remain unavailable and cannot receive free penalty credit.

Report paired raw time, overall/scenario penalized means, complete-delivery counts, successful-pair ratios, CPU, native RPC/evaluations, admission/readiness probes, helper lifetime, page count and intake overhead. Explain measured tradeoffs without adding nested timings or treating three pairs as a population estimate.

All six runtime pairs must be valid for a comparative performance statement. Report functional completion separately if a control is unavailable; comparison integrity remains unsatisfied and prevents a fully verified runtime nomination.

If R19 qualifies functionally, it may become the research runtime for further contextual work with explicit cost tradeoffs. This does not rewrite Cycle 18 or enable defaults. S18/S19 failures do not silently promote an experimental semantic fallback.

## 10. Development limits, freeze and acceptance gates

Use at most two nominated runtime/handoff candidates, one shared-reference repair family, one trace-justified withdrawal repair family, two actual-main development rehearsals and six targeted native/protocol diagnostic executions. Declare diagnostic purposes before execution; each is bounded to 900 seconds. Existing suites and fixed worker cohorts are separately named packages.

Allocate the two main rehearsals to concurrent delivery and the new occurrence-local journey. Six diagnostic slots cover baseline fresh/accumulated withdrawal, reference-contract faults, admission ordering, repaired withdrawal, and one justified follow-up. Preserve failed attempts. The two full history confirmations are separately predeclared post-freeze packages, not extra diagnostic retries.

Before acceptance, commit implementation/evaluator/profile/asset hashes, comparator builds, inputs, expectations, coverage checks, scopes, schedules, resource limits, exposure ledger and selection rule. Pin any main-loop change as treatment code. Runtime source, consumer and evaluator may not change during the fixed acceptance matrix.

| Gate | Required result |
|---|---|
| G1 — Native reference contract | Supported local/role cases resolve correctly; genuine conflicts, missing and stale states remain explicit |
| G2 — Recovery and evidence integrity | Source withdrawal, correlation, same-message Support, inventory invalidation and replay/restart semantics preserved |
| G3 — Admission and protocol safety | Actual versioned channel admission, coherent readiness, bounded waits, page integrity and truthful terminal states |
| G4 — Core delivery | R19 completes 6/6 runs with all obligations within the original limits |
| G5 — Contextual delivery | Inherited journeys 2/2 and new local-only journey 1/1, with verified path coverage and final current delivery |
| G6 — Worker coverage and correctness | S19 completes required cohorts and reference variants correctly; S18 controls are validly attempted and fully accounted for, with expected failures retained |
| G7 — Accumulated-history withdrawal | Both frozen combined-history confirmations complete under original native/checkpoint limits |
| G8 — Regression and reproduction | Full suite, relevant components, fresh inference, native parity, fault handling and published-source checks pass |
| G9 — Independent evidence | Genuine reviewed data/provenance reported; missing independent quality/calibration remains blocked |
| G10 — Publication and accounting | Frozen sources, all attempts, costs, artifact hashes and exact publication revision reproducible |

R19 functional nomination requires G3, G4, relevant G8/G10 checks and valid comparisons. S19 additionally requires G1, G2, G5, G6 and G7. G9's absence blocks independent quality/calibration claims, not completion of engineering work.

R19 nomination also requires every native semantic/evidence-preservation, withdrawal and fault check applicable to code changed in its runtime, including applicable G2/G7 coverage. A defect in shared withdrawal or native publication code cannot be waived as an S19-only failure. Record the changed-component-to-gate mapping; missing applicable evidence blocks nomination. Failures confined to the new S19 reference-resolution policy remain separately reportable. S18 controls may retain their expected semantic failures without themselves invalidating S19.

The fifteen main acceptance runs and two history confirmations are fixed. No result-selected retries. A necessary post-freeze repair gets a new lock and explicitly exposed targeted verification within remaining limits; it cannot overwrite the original frozen acceptance. Previously inspected variants remain exposed.

## 11. Independent evidence and verification

The existing pilot contains **twenty standalone messages plus ten sequences: thirty groups and 168 visible turns**. Preserve this corrected composition and immutable packet hash `6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670`.

Use the existing `.semantic/cycle-15/annotation-pilot/REVIEW_GUIDE.md` and coordinator/import path. Check whether genuine reviews have arrived. Do not recreate the queue, packet or coordinator bundle, or repeat already verified mechanical work unless the new projection requires it. [Review blocker][annotation].

Keep original labels, provenance, splits, ambiguity masks and prefix blinding. Before inspecting evaluation labels, lock any new import/scoring protocol. A later clarification must not rewrite earlier-prefix labels. Agent-authored cases and mechanical import fixtures are not independent reviews. No calibration fit or reviewer outreach is authorized.

Run the meaningful full suite from a fresh detached checkout using pinned installed assets. The historical count is 403; test count is not an improvement target.

Verify worker/native parity; source/participant/Support/dependency identity; same-version projection changes; ordinary and new-profile error serialization; current/history queries; original/clarification withdrawal; uncertain acknowledgement; stale publication; duplicate submission; restart and journal rebuild.

Check model/parser/encoder hashes, unchanged raw-score controls and one fresh/evicted inference path. Preserve applicable `1e-10` raw-score and separate `1e-5` padding tolerances. Exclude only the established transaction-hash and operational-timing fields from native parity. Declare new contract fields explicitly; do not hide semantic differences.

Reused installed assets are not an independent installation. Receipt reuse needs exact relevant hash agreement and clear exposure accounting. Fresh affected native execution remains required.

## 12. Resources, deliverables and publication

Declare a new Cycle 19 evidence root and absolute windows before substantive jobs. Never overwrite Cycle 18 evidence or reset an expired clock.

Retain **16 GiB aggregate registered RSS**, **6 GiB new artifacts**, **at least 20 GiB free disk**, **five-second maximum retained sampling gaps**, **two inference threads**, **four hours for inference-bearing work/eight hours for non-inference verification**, and a **twenty-minute verification/publication reserve**. The second window does not extend inference admission. Paid spend and fits remain zero.

Use the existing supervisor. Full history packages retain the original native/180-second checkpoint bounds and a maximum 1,800-second supervised package allowance. Count all diagnostics, rehearsals, confirmations, inference and failed attempts within the absolute window. Missing resources or inputs produce explicit unavailable/resource-blocked records, not smaller substitute workloads.

Record commands, revisions, settings, CPU/load, wall/CPU/RSS/disk, neural work, native RPC/evaluations, intake/helper work, waits, pages, retries and cleanup. Keep nested counters distinct; $0 paid spend is not zero local cost.

Execution order:

1. Baseline/source audit and exact old-failure reconstruction.
2. Shared resolver, admission handoff and trace-justified withdrawal repair.
3. Bounded development, coverage checks and fixed evaluation lock.
4. Worker acceptance, two history confirmations and fifteen main runs.
5. Fresh-checkout verification, evidence reconciliation and reports.
6. Commit, push and verify the published revision.

Create `docs/semantic-perception/cycle-19-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md` plus machine-readable evidence for:

- Runtime/semantic/consumer/main-loop/evaluator/build/asset locks.
- Typed reference resolution, current-projection provenance, conflicts and publication guards.
- Admission timestamps/acknowledgements, actual loop/helper/tool counts and budget decisions.
- Candidate/reference inventories, complete sequence accounting and new-journey path coverage.
- Fresh/accumulated withdrawal traces, uncertain-commit reconciliation and both full confirmations.
- Worker/main correctness, fidelity, final freshness, completion and cost tradeoffs.
- Tests, native parity, fault/replay/restart checks and fresh inference.
- Review availability, exact blockers, resources, failed attempts and artifact hashes.

Keep private/licensed text, weights, vectors, reviewer details and native journals outside Git. Publish permitted authored fixtures, numeric evidence and hashes. Preserve historical reports and all failures.

**Commit and push are required:**

1. Commit the implementation and frozen evaluation contract before acceptance.
2. Commit reconciled reports, public evidence, reproduction instructions and the final artifact manifest. Generate the manifest after report contents stabilize.
3. Stage explicitly and inspect the diff; exclude unrelated work and private artifacts.
4. Verify `fork` targets `machieke/iter` and push `research/semantic-perception` without force.
5. Preserve ordinary remote advances; recheck affected results after integration. Do not reset or rewrite another contributor's work.
6. Verify agreement between local HEAD, the remote Git branch SHA and the GitHub API SHA.
7. Verify relevant frozen hashes and reproduction entry points in the final published checkout. Finish with a clean delivery worktree and disclose preserved pre-existing unrelated files.

The final Codex response must give the full published SHA, branch/remote, publication verification, executed tests/cohorts, **6/6 core / 2/2 inherited / 1/1 new journey / 2/2 history** denominators, actual gate outcomes, reference/candidate changes, failures/unexecuted work, independent-review counts, costs and reproduction limitations. Link results, package matrix and reproduction guide.

**Definition of done:** the authorized implementation, bounded evaluation and research-branch publication are complete, with truthful outcomes. The functional target is an admitted occurrence that can participate in native contextual relationships throughout clarification, withdrawal and recovery, with complete current answers delivered within budget.

## 13. Pinned sources

All references identify the published Cycle 18 starting implementation. Proposed Cycle 19 names are requirements; adapt them to the actual repository and document the resulting contract.

[results]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/docs/semantic-perception/cycle-18-results.md
[reproduction]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/docs/semantic-perception/cycle-18-reproduction.md
[variant-audit]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/docs/semantic-perception/cycle-18-variant-failure-audit.json
[revision]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/contextual_revision.py
[binding]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/contextual_binding.py
[joint]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/joint_grounding.py
[lazy]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/lazy_grounding.py
[main]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/iter.metta
[workflow]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/answer_workflow.py
[adapter]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/experiments/semantic/cycle18_consumer.py
[cohort]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/docs/semantic-perception/cycle-18-exposed-cohort-plan.json
[pipeline]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/perception/atom_pipeline.py
[annotation]: https://github.com/machieke/iter/blob/d95d88c130f97dd83752f21feb8854f7f35b5b5f/docs/semantic-perception/cycle-18-annotation-blocker.json

