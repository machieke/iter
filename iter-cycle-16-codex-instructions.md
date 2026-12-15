# Cycle 16 — Usable Contextual Propositions in the Iter Agent

## 1. Mission and execution contract

Implement, evaluate, document, commit and publish Cycle 16 in `machieke/iter`, on `research/semantic-perception`, using the verified `fork` remote. The published baseline is **`a9805eca106dda3084c72d8672069e14e176e815`**. Read applicable repository instructions and inspect the actual starting branch. Preserve intervening and unrelated work; record a changed starting HEAD without resetting it or rewriting the pinned baseline.

The goal is to create native AtomSpace atoms representing concepts, occurrences, events and contextual relationships that the actual Iter anytime agent can query and revise. This cycle must connect correct native representations to complete usable answers through channel ingress and the real main loop.

Priorities, in order:

1. Reconcile learned and native event-role schemas without inventing role meanings or removing genuine uncertainty.
2. Deliver complete, current, structured answers within the existing tool-output limit.
3. Repair the demonstrated shared-argument and reference-binding boundaries through one bounded composition treatment.
4. Evaluate complete answer sets, correction and delivery, while maintaining the independent annotation handoff.

Keep the current encoder, Late Chunking, candidate policies, trained weights and numerical thresholds fixed. Keep experimental defaults off, identity decisions reversible and permanent ontology promotion disabled. This is a focused implementation cycle; no new embedding, rotation, scorer, solver, ontology or scheduler search is required.

Complete authorized local work and research-branch publication without pausing for routine permission. Paid API/GPU use, buying annotations, contacting reviewers, external transmission of private data, deployment and default-branch merging remain outside scope. Missing reviews must not prevent implementation and engineering validation.

## 2. Verified starting point

Read the pinned Cycle 15 results, protocol, atom contract, gates, effective profiles, structured worker/main receipts, correction provenance audit, validation and reproduction guide. Preserve the distinction between its semantic lock, fixture-only amendment and final publication. [Results][results], [reproduction][reproduction].

| Cycle 15 finding | Consequence for Cycle 16 |
|---|---|
| 386 tests passed; all 12 runtime trials completed | Preserve this engineering baseline; test counts do not measure contextual understanding |
| Required native answers passed in 3/12 main trials; complete delivered answers in 0/12 | Measure native fidelity, semantic correctness and delivery separately |
| Learned `external:ARG*` roles coexist with generic required roles containing `UNKNOWN` | Repair the native role contract at construction, not only the JSON display |
| `answers` returns a dictionary; existing pagination only handles lists | Apply output budgeting to the actual answer envelope |
| The main loop raw-truncates at 5,000 characters | Preserve the limit and deliver valid complete pages below it |
| Shared arguments and pronoun binding remain incomplete | Inspect event composition and the role-local referent boundary |
| Broader admission improved development candidate recall by 16.53 points but reduced complete-frame quality | Freeze admission/scorers while repairing representation and binding |
| Matched full-width fits and genuine joint choices did not beat the frozen grouping comparator | Do not repeat width or assignment sweeps |
| Zero untouched UP/Re-DocRED test groups and zero reviewed contextual labels | Exposed cohorts remain regression; independent quality and calibration remain unavailable |

The 3/12 native figure means the required authored checks passed. The old checker can accept one matching answer while ignoring additional unexpected events or a conflicting duplicate. It does not certify the entire current graph. [Checker][checker], [gates][gates].

Verified implementation boundaries:

- `perception/integrated_grounding.py`: learned roles become `external:` labels before composition.
- `perception/composition.py`: event construction inserts generic required slots; coordinated subjects receive limited handling, but shared objects need examination.
- `perception/joint_grounding.py`: role-local referents are constructed and passed into composition, potentially losing an already supported contextual binding.
- `perception/native_answers.py`: unknown participants determine resolution; context-wide hypotheses are repeated inside individual answers.
- `perception/integrated_runtime.py` and `iter.metta`: structured dictionaries bypass pagination before the string limit is applied.

These are starting points, not assumptions that every failure has the same cause. Trace actual native records before changing behavior. [Integrated roles][integrated], [composition][composition], [joint binding][joint], [answer reader][answers], [tool runtime][runtime], [main loop][main].

## 3. Native invariants and frozen controls

Native PeTTa state remains the semantic authority. Python may compute proposals and rebuildable projections. SQLite retains ingress/lease duties; it must not become a second semantic store. Queries, correction, restart and PLN checks must use actual native atoms. Keep source material in the contextual perception space; message text must not become executable MeTTa or an instruction inserted into `&self`.

Preserve occurrence versus referent versus concept, event type versus event instance, source-qualified assertion versus world truth, and competing alternatives versus coexisting participants. A local occurrence can be a usable event participant without a permanent global identity assignment. Genuine unresolved pronouns must remain distinguishable from ordinary local referents.

Reuse both frozen controls: the Cycle 15 operational reference and its retained `context-10-0/independent` learned control. Pin their encoder/parser/model hashes, global selection and identity policies, candidate ordering, scores, thresholds, caps and effective profiles. Reuse compatible cached vectors. Add explicit versioned role/answer/binding contract fields to new profiles and cache keys; historical profiles retain their historical behavior.

Schema mappings, role activation, repeated pages, replay and model scores must never create additional independent observations. Preserve source qualification and the existing Support semantics. Multiple projections of one source must not multiply PLN evidential weight. No unconditional identity union is authorized.

Maintain exact source, context, profile and operation-version guards. Readback-only changes must leave predicted native atoms unchanged. Construction changes require new versioned records and reversible source-interpretation updates; do not silently reinterpret archived Cycle 15 atoms as Cycle 16 output.

## 4. WP01 — Establish a consistent event-role contract

### 4.1 Declare the schema that an event actually uses

Add a versioned frame-role contract at the learned-role/composer boundary. It must identify the applicable predicate/frame or roleset, construction where relevant, source role namespace, canonical role mapping if known, supported multiplicities and required-versus-optional slot policy. Record the mapping's origin and applicability conditions.

An initial audited mapping may cover a small declared set such as repair, inspect and overheat. State that coverage explicitly. Use existing verified frame resources where available; record their revision and license. Never use benchmark gold rolesets or `ANNOTATED_FRAME_V15` metadata to determine an automatic prediction.

Do not equate every ARG0 with agent or every ARG1 with patient. Do not equate syntactic subject with semantic agent across active/passive constructions. Preserve the original external label and model/source provenance, even when a canonical interpretation is available.

For a supported mapping, the same binding must satisfy the corresponding role requirement without creating a contradictory empty duplicate. For example, a mapped repair frame must not retain both a bound external agent role and an unrelated `agent=UNKNOWN` placeholder for that same slot. Preserve distinct participants and genuinely distinct roles; deduplication must follow the explicit equivalence contract.

When a roleset is unrecognized or ambiguous, retain its external roles and mark the schema/mapping uncertainty. Do not manufacture a generic two-role frame merely because the trigger is verbal or nominal. Missing optional adjuncts do not imply an unresolved mandatory participant. Requiredness itself must be declared; an unannotated inventory is not proof of completeness. Preserve implicit or omitted participants distinctly from negated/nonexistent participants, and never reclassify a required slot as optional after a fixture fails.

### 4.2 Make resolution specific enough to be useful

Represent separately, using a documented versioned schema:

- Which role schema/mappings are known or unresolved.
- Which participant bindings are local, supported contextual references, alternatives or genuinely missing.
- Which required fields are missing for the declared frame/query.
- Whether an assertion is current and source-qualified, and which evidence supports it.

An answer can faithfully expose an unresolved role and pass representation fidelity. It cannot pass a fixture requiring resolution merely by changing a status label. `SOURCE_QUALIFIED_INTERPRETATION` must not become a claim of calibrated confidence or independently verified truth.

Canonical roles and original labels must be queryable from native state after restart. A Python-only alias table that makes evaluation pass while native queries retain contradictory placeholders is insufficient. New mapping metadata is interpretive provenance, not another Support observation.

### 4.3 Preserve collections and historical semantics

Retain repeated roles, ordered participant collections where meaningful, discontinuous occurrences, shared arguments across distinct events, and nested event references. Separate a set of possible assignments from several participants present in one assignment.

Apply the role contract to both controls and publish before/after native differences. Under this contract-only treatment, original external-role predictions, candidate IDs, scores and source evidence must remain unchanged. The component adapter must not double-count external and canonical views or silently suppress unmapped predictions. Keep legacy score reproduction separate.

## 5. WP02 — Deliver bounded, complete native answers

### 5.1 Define a current-answer projection

Introduce a versioned answer contract, for example `native-answers-v16`, with explicit compatibility handling for v15. Define the query scope before evaluation: conversation/context, source/version or event filters, current versus historical mode, and any predicate restriction. Use identical scopes across compared profiles.

A complete answer must preserve the information needed to reconstruct its current native meaning: event identity, directed predicate, role contract, participant collections and occurrence references, polarity, modality, attribution, quotation, time where represented, source/version/profile, active evidence references and explicit unresolved fields.

Return stable IDs for detailed evidence, occurrence components and alternatives. Retrieve those details through bounded pages when needed. Avoid repeating all conversation hypotheses inside every answer. Event-associated alternatives must be correctly associated with that event/source. Historical and superseded hypotheses remain retrievable with explicit status and version, separately from current accepted answers.

Lock which linked records are mandatory for completion: participant occurrence/message IDs and components, role/mapping status, required alternatives, source versions and active evidence status, plus any other fields required by the query. Those records count as delivered only when the actual consumer receives them. A private checker must not dereference missing IDs from a journal. Surface descriptions must come from visible message text or delivered source fragments. Optional full provenance and history may remain lazy.

Deduplicate repeated transport representations of the same reference using stable IDs while retaining every distinct binding/provenance record in retrievable native detail. Do not discard participants, scope or evidence to fit a page. An ID is useful only when the consumer can resolve it through the authorized tool interface.

### 5.2 Budget the actual serialized response

Keep `MAX_TOOL_OUTPUT_CHARS=5000` unchanged. Budget after JSON escaping and all wrapper fields, using the exact unit and serialization path enforced by Iter. Include Unicode, quotes, backslashes, long identifiers and envelope overhead in the checks.

Every actual tool message must remain valid structured data. Never rely on raw string truncation to produce a page. If a guarded path detects an oversized response, return a bounded explicit error rather than malformed JSON; that error does not count as successful answer delivery.

Pagination must provide deterministic ordering, stable record IDs, a query/snapshot identity, a continuation cursor and an explicit completion state. Each successful continuation must advance. Empty complete answer sets are valid; empty non-advancing continuation loops are not.

If one event cannot fit in one response, provide a manifest and bounded participant/detail pages, including positions and reconstruction metadata. Do not mark the event or answer set complete before all required parts are available. Nested expressions may use resolvable event references rather than unbounded recursive expansion. Verify lossless reconstruction, including an event whose participant collection crosses a page boundary.

The agent-side consumer must follow the actual returned continuations within its declared call/work budget. Out-of-band journal reads, a hash alone, or a favorable first page do not count as delivery. Record pages, calls, bytes/characters and reconstruction costs. Larger queries may truthfully remain incomplete at a finite budget; they must never be reported complete, and they fail a test whose declared answer set was required to finish.

### 5.3 Define consistency during correction and refinement

Bind each cursor to the complete query scope, relevant native read/source versions, answer contract and effective profile. Relevant role, reference, scope or Support refinements invalidate the semantic view even when the message/source version is unchanged. Reuse an existing native snapshot/transaction mechanism if suitable; otherwise implement version checks that prevent mixing state across native reads.

Choose and document one bounded consistency policy: continue a retained immutable snapshot, explicitly labeled as historical after changes, or invalidate the cursor with a bounded `STALE_CURSOR` response and restart against current state. A current-answer consumer must verify freshness at completion. Correction, refinement, profile changes or restart must not silently combine old and new participant/evidence pages.

A snapshot that became historical cannot satisfy a current-answer gate. Restart/retry consumes the existing call/time allowance; after its bounded exhaustion, return an explicit incomplete/stale result rather than claiming current delivery.

Reject cursors for another context or incompatible scope/profile. Use semantic versions relevant to the queried view; operational telemetry and unrelated conversations must not cause needless invalidation or prevent progress. A rebuildable cache may accelerate reads, but cannot override native active support. Bound retained snapshots/cursors and cleanup; do not introduce an unbounded archive.

## 6. WP03 — Repair contextual participant binding

Keep this to one declared composition treatment with two independently switchable mechanisms: shared-argument propagation and contextual-reference preservation. No model fitting or threshold search is authorized. Run targeted development ablations for the two mechanisms; avoid a broad factorial sweep over unrelated policies.

### 6.1 Shared and coordinated arguments

Trace the registered occurrences, parser frames, role assignments and native expressions for the failed shared-object case, “Mira repaired and inspected the pump.” Both events need their own identities and their correctly supported participant bindings.

Use the relevant syntactic construction and local frame evidence to propose a shared argument. Record the trigger/argument evidence and rule version. Preserve multiple participants in a coordinated role. Propagation must not overwrite an event's explicit competing argument or copy arguments across incompatible clauses, attribution boundaries or unrelated events.

Contrast shared-object and shared-subject constructions with explicit different objects/subjects, passive variants and distractor events. Preserve the polarity and modality of each event independently. If the construction admits multiple readings, retain alternatives rather than forcing sharing.

### 6.2 Preserve usable contextual reference evidence

Inspect the transition from native identity/reference state to role-local referents in `JointPipeline._assertions`. Determine whether a valid existing binding is discarded there before adding another resolver.

When active native evidence already supplies an applicable contextual interpretation, let the role refer to it through a reversible, source-qualified link. Preserve the exact observed pronoun occurrence as well as the antecedent reference. Keep local event participation distinct from a permanent entity merge.

If the existing identity path cannot handle the declared simple cases, admit one bounded local reference rule within this same treatment. Freeze its scope, candidate ordering and abstention conditions on development; use existing registered occurrences and preserve competing candidates. This changes contextual binding interpretation, not the frozen global mention/candidate or identity-scoring policy. Do not assume a pronoun's antecedent from proximity alone or label heuristic scores as probabilities.

Evaluate “Alice inspected the engine. She repaired the pump.” alongside cases with multiple plausible antecedents, changed speaker/quotation scope and explicit nonidentity. An ambiguous prefix must remain ambiguous. Adequate explicit clarification must revise the relevant active interpretation rather than merely adding an unrelated correct event alongside the unresolved one.

Record the original occurrence and clarifying evidence as dependencies of the revised interpretation. Correction or withdrawal of either must invalidate dependent bindings and PLN derivations without removing unrelated evidence. Historical prefix snapshots must remain faithful to what was known at that prefix; later context must not leak backward.

The supported interpretation must survive native query, restart and rebuild. A detached Python answer or a test-only name/pronoun lookup does not satisfy this package.

## 7. WP04 — Evaluate complete answers and meaningful failures

### 7.1 Four separate measures

| Measure | Required comparison |
|---|---|
| Native representation fidelity | Readback/projection preserves the current native snapshot, including its unknowns and alternatives |
| Authored proposition correctness | The complete predicted answer set in the declared scope matches the fixture's specified semantics |
| Delivery fidelity | Pages actually returned through Iter reconstruct every required field of that native answer snapshot |
| Useful delivered answer | The authored semantic answer is correct, current, complete and delivered within the locked deadline/call budget |

Delivery fidelity can pass when extraction is wrong. Semantic correctness can pass while transport fails. Publish separate counts and conjunctions; never replace useful delivered answers with process success, predicate substrings or a returned identifier.

### 7.2 Strengthen the checker without tailoring it to predictions

Require exact current answer-set comparison within the preregistered fixture/query scope, using canonical event identities, direction, participant multisets/collections, required scope, source versions, evidence and unresolved status. Reject unexpected in-scope accepted events, stale support and conflicting active answers. One correct duplicate must not hide an incorrect duplicate.

Represent legitimate alternative interpretations separately from simultaneously accepted claims. An expected ambiguous case may specify a set of permitted alternatives and fields that remain unresolved. Do not enforce an artificial single gold answer where the authored statement permits multiple readings.

Declare completeness masks for genuinely unannotated fields. A required field that is missing, unrepresentable or not delivered is a miss. For quotation or nested-event fixtures, enumerate the reporting/nested events in the expected answer scope or explicitly restrict the query in advance. Do not discard inconvenient extra predictions after seeing them.

Use independent checker negative controls: reverse arguments, attach roles to another event, remove one repeated participant, change polarity/attribution, inject an extra accepted event, add a conflicting duplicate, substitute stale evidence, and omit a required page. Each mutation must fail for its stated reason. These checks verify the evaluator; they are not new natural-language quality samples.

Preserve the Cycle 15 correction-check amendment: join Evidence to the native Support source-group stamps used by PLN. Do not reinstate the erroneous direct Evidence-ID comparison. Retain the original and corrected historical receipts.

### 7.3 Freeze a small engineering fixture set

Retain the twelve Cycle 15 authored worker fixtures and their historical outcomes. Before Cycle 16 acceptance evaluation, freeze at most twelve additional contrast pairs, for at most 36 worker-level scenarios in total. Record multi-prefix checkpoints separately from independent scenario/source counts.

Cover role-schema compatibility and an unmapped frame; active/passive direction; required versus optional missing roles; repeated/coordinated participants; shared versus explicit different arguments; local reference versus ambiguous antecedents; clarification and authorized correction; negation/hypothetical/quotation scope; and empty/current/history answer sets. Add bounded transport fixtures for Unicode, an oversized single event, multi-page results, stale cursors and restart.

Keep development examples distinct from a small sealed variant set with different wording, participant order, distractors and multiple events. Freeze expectations before running acceptance. These remain authored engineering/semantic diagnostics even if another agent wrote them; do not call them independent natural-dialogue annotations.

All language fixtures must enter the configured worker through real message ingress. Do not preinsert expected semantic atoms. Transport-only and representation-only stress fixtures may use controlled native structures, but must be labeled as such and cannot count as automatic extraction success.

## 8. Comparison sequence and selection

Use the following bounded sequence. A shared repair must be applied consistently to both controls; original Cycle 15 results remain immutable.

| Arm or comparison | Purpose |
|---|---|
| Frozen operational reference and frozen retained learned control | Historical native/component controls; reproduce selected receipts without repeating their full old experiment grid |
| Contract/delivery repair applied to each control | Isolate schema, current-state projection and delivery effects while preserving original extraction decisions |
| Repaired operational reference plus the bounded composition treatment | Primary new semantic comparison |
| Repaired learned control plus that same treatment, only if development evidence warrants it | One optional diagnostic combination; no new feature/threshold family |

Run the shared/reference mechanism ablations on the targeted development cases. Full exposed component evaluation needs only the repaired controls and the nominated composition treatment; do not multiply every diagnostic into a full benchmark arm.

The **repaired operational reference is the fixed comparator for semantic changes**. The learned control is also reported, but do not switch the comparator to whichever grouping result makes a treatment look strongest. Distinguish extraction changes from newly available canonical-role projections.

Selection order:

1. Native representation, source/version, evidence, current/history and pagination consistency contracts pass.
2. The declared engineering delivery suite reconstructs complete native answers through actual tool handling, with no truncation or hidden missing fields.
3. All mandatory development semantic-contract fixtures pass, including resolution after adequate clarification and correct abstention on unresolved prefixes.
4. Against the repaired reference, the nominated semantic treatment preserves already-correct development cases and improves at least one diagnosed shared-argument/reference failure. Require argument, role and grouping macro F1 each to remain within two percentage points of the repaired reference on the fixed development cohort and compatible component projection. Do not waive this safeguard through an explanation written after results; report all original counts.
5. Tie-break eligible policies by complete useful development answers, fewer changed stages and lower measured cost, in that order. Component F1 alone cannot override a failed native or answer contract.

Use at most two development actual-main rehearsals for eligibility, accounted separately; reserve the locked repeat matrix for acceptance after selection. Freeze the implementation/profile, query scopes, fixture expectations, component adapter, selection rule and resource plan before acceptance/regression execution. Do not use the sealed variants or repeated runtime results to retune the selected treatment.

If no semantic treatment qualifies, retain the repaired operational reference where its engineering contracts pass and report its remaining semantic failures. If no repaired policy passes those engineering contracts, retain the historical opt-in reference and report the repair as incomplete. Still run the declared acceptance diagnostics for the nominated candidate, clearly labeled, rather than silently dropping failed work. Defaults remain off in every outcome.

## 9. Actual main-loop verification

Use the real `iter.metta !(main)` entrypoint, persistent native worker and actual tool response serialization. The existing deterministic local transport is acceptable for integration testing; state that it does not measure live generative behavior.

Reuse the two Cycle 15 loaded scenarios—ordinary and warm in-flight correction—with three matched repetitions for the repaired operational reference and the development-selected candidate: at most **12 core trials**. If no semantic treatment qualifies, compare against the frozen nominated candidate and label it ineligible; retaining the reference must not erase that candidate's acceptance results. Deduplicate only when complete effective profiles are identical.

Target the historical ten core calls. If the measured development page forecast requires continuations, preregister the core schedule and a deterministic continuation/retry policy with at most 16 total calls per trial, matched across profiles; do not expand the allowance after failure. Execute every required core/continuation call, without dummy fetches to exhaust unused allowance. Preserve the existing controlled CPU load, five-second per-call limit and 240-second total batch boundary including startup and warmup. Record changed requests and actual page/call costs; do not claim identical historical workload if it changed.

Add at most **two targeted actual-main journeys** for the selected or explicitly nominated candidate:

- A shared-argument and ambiguous-reference sequence followed by explicit clarification, with complete answers checked at each visible prefix.
- A paginated answer set interrupted by correction/refinement, demonstrating the declared cursor policy, complete current reassembly and dependent retraction.

Lock each journey's exact ingress schedule, query scope, required answers, call schedule and a maximum of 16 tool calls before acceptance. Keep the same five/240-second limits. Include at least one restart/readback check through the configured path. These journeys are additional semantic coverage; report them separately from the historical two-scenario matrix. The acceptance ceiling is 14 main runs before profile deduplication, not an open-ended stress grid.

At bounded existing checkpoints record readiness, ingress, durable admission, publication, native query, each delivered page, complete reconstructed answer, correction and main exit. Charge probes, reconstruction and cleanup consistently. Report first observed complete native snapshot, first faithful delivered snapshot, first authored-correct native answer and first useful delivered answer separately. These are observed checkpoints, not the unobserved earliest possible availability.

Define Cycle 16 charged completion as the latest of required native-job completion, required tool calls and reconstruction finishing, and clean main exit. Measure its 240 seconds from trial start, including readiness, warmup and probes. Retain the historical native-completion timestamp separately. Supervisor/load-process teardown and postmortem reporting may follow that boundary but need their own wall-time and cleanup receipts; do not move page retrieval or reconstruction into uncharged postprocessing.

Every noncancelled admitted job and every planned call must finish, and main must exit cleanly within budget. Expected supersession/cancellation has its own exact outcome. Pending forever, missing calls or incomplete page collections fail their relevant gates even when the process exits successfully. Retain startup/warmup and all failed attempts; do not subtract them to create a pass.

Reuse the existing supervisor, native RPC timing and resource monitoring. Limit new fault checks to risks introduced by the repair: correction between pages, stale publication, replay/deduplication and restart/cache loss. Preserve existing lost-ack and monitor-cleanup regression tests without creating another monitoring research project.

## 10. Data, statistical interpretation and independent review

Reuse the legitimate fixed training/development assets without fitting new models. The 48 UP development sources, 54 exposed UP regression sources and previously used Re-DocRED sources retain their historical exposure status. No fresh cohort is currently established. Do not relabel new bootstrap samples or authored variants as untouched natural data.

Run the selected native path on the exposed UP regression cohort with the same versioned component adapter applied to baseline and treatment. Preserve the known unmatched token-head projection loss in denominators. Check global selection, candidate scores and unchanged relation/identity policies for unintended changes. Reuse fixed relation cases as regression checks; a new relation benchmark sweep is unnecessary.

Report complete native-frame, argument and role counts/F1, plus authored whole-answer correctness and delivered-answer counts. Use source-level paired estimates where informative. If reporting component intervals, preregister 10,000 paired source bootstrap resamples, seed 16 and a three-endpoint family—argument, role and complete-frame grouping—with two-sided alpha .05/3. Recompute pooled counts for micro estimates. These intervals describe exposed regression/development variability and cannot establish fresh confirmation. Small authored fixture pass rates are not population calibration estimates.

Reuse the immutable 300-dialogue annotation packet and the existing 20-message/10-sequence pilot. Preserve packet hash, splits, prefix blinding and immutable original annotations. The baseline packet hash is `6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670`. Verify it before use. [Review handoff][review].

Do not generate another queue merely to report delivery again. Keep the existing pilot guide/forms/import/adjudication bundle usable, and update only the versioned projection/answer instructions affected by this cycle. Expose one clear handoff location and the exact outstanding human action. Absent attribution and uncertain unresolved-case coverage remain limitations; sampling cues are not reviewed labels.

If actual independent reviews arrive, preserve reviewer provenance, conflicts, acceptable alternatives and completeness masks; keep final examples sealed and double-reviewed/adjudicated for confirmatory use. Import and score them only under a separately locked reviewed-data protocol. Do not self-certify agent labels, contact reviewers or purchase review work.

Zero reviewed labels remains `BLOCKED_ANNOTATION` for calibration, selective commitment and independent graph/query utility. This single evidence limitation must not block implementation, exact native checks or truthful engineering completion. No probability threshold or new confidence calibration is part of the unreviewed cycle.

## 11. Acceptance gates and outcome accounting

| Gate | Required result |
|---|---|
| Role-contract fidelity | No contradictory duplicate placeholders for a declared mapped slot; original labels/provenance retained; genuine unknowns and unmapped schemas remain explicit; repeated/shared participants survive native queries and restart |
| Current-answer fidelity | Exact recovery of the declared current native answer set, scope, active evidence and source/profile versions; history and hypotheses are explicitly separate |
| Bounded transport | Every required actual tool envelope valid and within 5,000 characters; complete page reconstruction; oversized-event and stale-cursor cases handled without loss or false completion |
| Authored semantic correctness | All required acceptance fixtures match their complete declared scope, including contrasts, ambiguous prefixes and adequate clarification; no favorable-duplicate or extra-event loophole |
| Useful main-loop answers | Required semantic answers are delivered completely and currently within the locked call/deadline budgets, measured separately from runtime completion |
| Runtime completion | All admitted core/journey runs complete every planned call and clean main exit within five/240-second limits; cancellations and all attempts accounted for |
| Native integrity and regression | Version guards, support/retraction, PLN source grouping, parity, restart/rebuild and unchanged controls verified; numerical/native differences explicitly attributed |
| Independent evidence | Reviewed counts and handoff remain truthful; independent quality/calibration unavailable until suitable reviews exist |

Report each gate as pass, fail or genuinely unavailable with its denominator and evidence. A failed implementation gate is not blocked by missing annotations. An honestly unresolved native answer may pass fidelity while failing a fixture that requires resolution. Reference retention, policy rejection and unavailable independent evidence are valid findings; do not describe them as semantic gains.

## 12. Resources, reproduction and publication

Reuse pinned local PeTTa, parser, encoder and numerical assets. Retain ceilings of 16 GiB aggregate registered RSS, 6 GiB new Cycle 16 artifacts, at least 20 GiB free disk, five-second maximum retained sampling gaps and two inference threads. Declare a new Cycle 16 output root and absolute four-hour neural/eight-hour numerical work windows before substantive jobs; no reset after failure. Reserve at least 20 minutes for verification and publication. There are no new training fits in the primary plan.

Forecast native publication/query volume and page counts on a small development pilot. Count encoder forwards/tokens, native RPCs, answer assembly, serialization, page retrieval, reconstruction, startup/warmup, CPU/RSS/disk, retries and cleanup. Record missing counters and interrupted tails. Zero paid spend is not zero local cost. Do not delete shared assets or unrelated work to satisfy admission limits.

Execution order:

1. Reproduce the pinned baseline's relevant tests/receipts and audit native failure examples.
2. Implement role contracts and bounded current-answer delivery; verify fidelity on both controls.
3. Implement and ablate the bounded shared/reference binding treatment on development.
4. Lock the candidate, evaluator, fixture variants, resource plan and acceptance schedules.
5. Run exposed regression, frozen worker fixtures, actual-main matrix/journeys and relevant faults.
6. Verify a fresh detached checkout, reconcile costs/failures, document outcomes and publish.

Create `docs/semantic-perception/cycle-16-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md` and concise machine-readable evidence for:

- Baseline/profile/asset and query/fixture/selection locks, with development versus acceptance scope.
- Role-schema applicability, original-to-canonical provenance and required/optional/unmapped cases.
- Current-answer, history and pagination contracts; reconstruction/cursor/oversize receipts.
- Shared/reference mechanism diagnostics, native changes and exposed component regression.
- Full-answer checker negative controls, native versus delivered outcomes and prefix timestamps.
- Actual-main attempts, call/page budgets, runtime/resource/failure ledgers and cleanup.
- Native support, correction, PLN, parity, replay/restart/rebuild verification.
- Existing annotation handoff status, reviewed counts and affected adapter compatibility.
- Artifact hashes and exact reproduction commands/revisions.

Keep private/licensed corpus text, weights, vectors, reviewer details and journals outside Git. Publish permitted authored fixtures, manifests, numeric evidence and hashes. Preserve all earlier reports and failed attempts.

Run the meaningful full test suite from a fresh detached checkout, with baseline 386 tests as historical reference. Tests must cover the identified semantic, transport and concurrency risks; test-count growth is not an objective. Verify worker/offline native parity, selected actual-main behavior, correction/retraction, restart/rebuild and one fresh/evicted inference check. No repeated numerical refit is required for unchanged weights; verify their hashes and raw scores. Retain applicable `1e-10` raw-score and separate `1e-5` padding tolerances.

Native equality exclusions remain limited to declared transaction hashes and operational timing. Never exclude participants, role mappings, active evidence, hypotheses or scope to obtain parity. Reused assets/environment in a fresh source checkout are not an independent installation.

Commit implementation and locks before acceptance. Post-freeze reporting/checker amendments need separate provenance and verification; changed semantic behavior requires a new lock and affected rerun. Preserve original failures, and label affected variant reruns as exposed post-fix diagnostics. A new commit does not restore sealed status or authorize rewriting expectations to match predictions. Do not overwrite historical failed receipts or rewrite source hashes to match later code.

Push the research branch to `fork` without force. Verify local HEAD, remote Git and GitHub API SHAs agree; finish with a clean tree. Keep defaults and permanent promotion off. The final report must state the exact tested profiles, which native and delivered propositions improved, remaining failures, gate denominators, actual reviews, costs, omissions and reproduction scope.

**Definition of done:** the authorized repairs, bounded evaluations and publication are complete, with truthful gate outcomes. The functional target is a message-to-native-proposition-to-delivered-answer path that preserves roles, scope, uncertainty and evidence, supports correction, and finishes within the agent's budget. Failure to reach that target must remain visible even when the implementation and report are delivered.

## 13. Pinned sources

All references below use the published Cycle 15 revision. Inspect the corresponding local code before implementation; new contract names in this brief are proposed design requirements, not claims that APIs already exist.

[results]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/docs/semantic-perception/cycle-15-results.md
[reproduction]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/docs/semantic-perception/cycle-15-reproduction.md
[gates]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/docs/semantic-perception/cycle-15-gates.json
[checker]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/experiments/semantic/cycle15_runtime.py
[integrated]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/perception/integrated_grounding.py
[composition]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/perception/composition.py
[joint]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/perception/joint_grounding.py
[answers]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/perception/native_answers.py
[runtime]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/perception/integrated_runtime.py
[main]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/iter.metta
[review]: https://github.com/machieke/iter/blob/a9805eca106dda3084c72d8672069e14e176e815/docs/semantic-perception/cycle-15-annotation-handoff.json
