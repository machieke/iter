# Cycle 15 — From Registered Mentions to Correctly Scoped Propositions

## 1. Mission and execution contract

Implement, evaluate, document, commit and publish Cycle 15 in `machieke/iter`, branch `research/semantic-perception`, using the verified `fork` remote. Published baseline: `1e31771663d97d7bea89ddf5238a141cf2b51b28`. Read applicable repository instructions and inspect the actual starting branch. Preserve intervening and unrelated work; record a changed starting HEAD without resetting it or rewriting the pinned comparison.

The goal is natural-language-to-AtomSpace cognition in the actual Iter anytime agent: retain uncertain occurrences, attach them to the right events and roles, express contextual relationships with evidence and scope, and revise the native graph when context changes. Embeddings support these decisions; registered spans and proposed predicates are intermediate results.

This cycle has three priorities:

1. Determine exactly where registered arguments become unavailable, and repair the bounded argument/role decision path.
2. Measure complete native propositions and answers faithfully, including repeated roles, alternatives and scope.
3. Complete the targeted runtime diagnosis and make the existing independent annotation packet usable for review.

Keep high-recall registration, Late Chunking, the encoder contract, global mention/identity policies, native semantic authority and the operational reference as controls. Maintain opt-in defaults, reversible identity hypotheses and disabled permanent ontology promotion. Do not start new embedding-model, rotation, ontology, archival or scheduling sweeps.

Complete authorized local work and publication without pausing for routine permission. Paid API/GPU use, buying annotations, contacting reviewers, deployment, external transmission of private data and merging to the default branch are outside this brief. A missing reviewer must not stop implementation, diagnostics or preparation of a reviewable handoff.

## 2. Baseline findings and questions

Read the Cycle 14 results, architecture, protocol, effective profiles, locks, runtime attempts, annotation guide/status, oracle/readback audit, error analysis, validation and reproduction artifacts at the pinned revision.

Cycle 14 established actual integrated worker/offline native parity. Its published revision reports 380 tests; the frozen semantic implementation `99c49f0a036cf2b516ab267a0c027b57882d8ce4` reports 377, with subsequent operational recovery separately verified. Reproduce the published baseline in a clean checkout and keep historical revision attribution intact. [Results][results], [validation][validation].

| Observation | Consequence for Cycle 15 |
|---|---|
| Fresh role evaluation: argument F1 45.45→52.11%, role F1 36.10→36.80%, grouping F1 13.54→11.02% | More admitted arguments did not establish better complete events; the locked semantic gate failed |
| 274/275 gold argument occurrences registered | Registration is distinct from usable event–argument candidate coverage |
| Role candidates require an `ENTITY` kind, same sentence and nearest-32 admission; attachment filtering keeps at most eight | Audit and isolate the effect of each restriction |
| The contextual role readout averages each 1,024D token vector into 32 values before forming its 128 contextual features | A full-width readout comparison is still needed; the encoder itself stays fixed |
| Existing joint composition chooses spans for already admitted role/head decisions | Identical joint/independent scores did not test reconsideration of role labels or excluded heads |
| Relation F1 5.87→4.42% on exposed regression data; more alternatives increased output volume | Compare scorers with matched proposal budgets before claiming better semantic evidence |
| Gold native state retained 234 arguments/124 frames, while an older readback collapsed repeated roles | Fix evaluation projection before judging new models |
| 23/24 recorded runtime cells passed; the loaded warm correction exceeded the 240-second batch budget | Preserve the failure and diagnose charged pre-ingress and main-loop time separately |
| 200 messages and 100 sequences queued, zero independently reviewed | Reuse the packet; deliver a concrete review handoff without manufacturing gold |

These are historical measurements, not fresh Cycle 15 evidence. The 54 previously fresh UP groups are now exposed. All 500 sources in the pinned Re-DocRED test pool were already exposed before Cycle 14. Do not relabel either population as a new confirmation set. [Results][results], [role code][role-code], [joint code][joint-code], [readback audit][readback-audit].

Research questions:

- Does bounded argument admission expose relevant candidates that the current entity-oriented filter excludes?
- Does retaining the native contextual width improve decisions on the same candidate population?
- Do explicit head/role alternatives allow bounded joint assignment to improve complete frames?
- Can actual native answers distinguish direction, event attachment, scope and unresolved context while meeting the existing execution constraints?

## 3. WP01 — Repair native readback and build the argument loss ledger

### 3.1 Preserve all represented structure

Repair the repeated-role readback problem before the new evaluation lock. Native event participants are a collection of role–argument occurrences, not a dictionary with one value per role. Preserve repeated roles, coordinated participants, two events sharing an argument, nested/discontinuous occurrences, and competing alternatives. Distinguish alternatives from participants that coexist in one interpretation.

Apply the same corrected evaluator to the frozen baseline and every new arm. Preserve legacy-score reproduction separately. An evaluator-only repair must leave the native predicted state unchanged. If a new native contract is necessary, version it and record an explicit migration/projection; never exclude participants, scope, hypotheses or support from equality to obtain a pass.

Run exact gold serialization/native readback on every representable labeled example in the admitted diagnostic cohort. Require lossless recovery of event identities, role multiplicity, head/span references, supported scope and evidence fields. Maintain a ledger for truly unsupported annotation fields; do not silently omit them from end-to-end denominators. Gold serialization tests representation/readback fidelity, not automatic extraction quality. [Readback audit][readback-audit].

### 3.2 Measure the complete decision path

For every gold event–head attachment and event–head–role triple where component labels permit, record:

1. Gold trigger availability and whether the automatic trigger/frame was admitted.
2. Occurrence registration, with stable IDs and exact head/span mapping.
3. Argument-kind eligibility and sentence/context restrictions.
4. Candidate ranking and the nearest-head or other candidate cap.
5. Attachment score, threshold and absence/unresolved decision.
6. Per-frame output cap and other composition-stage head limits.
7. Role-label alternatives and label selection.
8. Span binding and native role activation.
9. Event grouping, publication and readback.

Record the first failing stage and all overlapping exclusion reasons. Report denominators separately for unique occurrence heads, event–head attachments and event–head–role triples. One head may participate in several events; deduplication must not hide missing attachments.

Audit the scope of each bound rather than assuming it. In particular, record whether the 16-head composition-stage bound operates per current trigger/view/document and whether it ever binds on the learned eight-head path. Do not list a limit as causal when it excluded no relevant candidate.

Stratify errors by argument/role type, quantity/time/modifier versus entity, repeated role, sentence distance, trigger error, nested span and unresolved context. The historical 16 retained-but-inactive NUM occurrences were a development diagnostic, not the fresh final cohort.

Report separate ceilings for registration, admissible attachments, bounded assignment and representable native output. A trigger oracle changes the event population. A gold-admission oracle that injects missing gold heads while retaining false candidates differs from a gold-only candidate universe that removes false candidates. A role/predicate-label oracle must leave unmatched accepted predictions unchanged unless filtering is explicitly part of the intervention.

## 4. WP02 — Expose usable arguments and retain real role alternatives

### 4.1 Bounded argument admission

Replace the assumption that only entity-typed occurrences can fill event roles. Consider registered quantities, temporal expressions, modifiers, clauses and other heads when the predicate/context supports their use. Preserve typed evidence and the ability to decline an attachment. Eligibility must not require the gold label at inference.

Keep the primary candidate cap at 32 heads per automatically admitted frame so admission comparisons remain matched. On development, compare the frozen policy with at most two bounded policies: a broader registered-head policy and, if necessary, one policy reserving capacity for distinct syntactic/argument classes. Define deterministic ranking and tie-breaking. Keep same-sentence versus cross-sentence scope explicit; do not silently enlarge it while attributing gains to kind eligibility.

All registered occurrences remain available even when a frame does not admit them. No destructive suppression or irreversible identity merge is permitted. Preserve shared arguments and repeated roles. Use parser and type cues as evidence; do not universally equate ARG0 with Agent or ARG1 with Patient.

Keep the existing eight-output-head bound for the primary matched comparison. If development diagnostics demonstrate a concrete cap bottleneck, admit at most one separately labeled higher-cap diagnostic with measured cost. It must not be presented as a matched-cap gain. Do not create a cap/solver sweep.

### 4.2 Separate changes through a fixed comparison sequence

Keep the unchanged Cycle 14 operational reference as the practical baseline. Also retain the failed Cycle 14 learned-role treatment as a diagnostic control because it exposes the admission/readout path being repaired.

Use the following sequence on development, with exact configuration receipts:

| Comparison | What changes | What remains fixed |
|---|---|---|
| Admission-only | Kind eligibility/ranking policy | Frozen learned scorer, features, thresholds, output budget and assignment |
| Readout comparison | Block-mean versus full-width features, each trained under the same protocol | Trigger/head population, labels, splits, normalization policy and assignment |
| Assignment comparison | Independent versus bounded joint head/role choice | Same candidates, readout scores, available alternatives and output budget |

The admission-only treatment tests a changed candidate distribution with frozen weights; label it accordingly. For the learned readout comparison, refit both feature variants on the same corrected candidate population. Do not compare a newly trained full-width model against an obsolete fit and call the difference purely dimensional.

Choose a final treatment on development only. Combine stages only when their isolated development evidence supports doing so and the combination is measured. Retaining the operational reference is a valid outcome.

### 4.3 Permit decisions the joint solver can actually reconsider

Expose at least the top two role-label alternatives per admitted head, with attachment and role scores, plus explicit unattached/unresolved alternatives. Keep scores uncalibrated unless suitable independent calibration data exist. Retain the C14 argmax-plus-attachment-threshold path as a control.

Both alternative-role comparisons receive all heads admitted by the matched 32-head candidate policy, before the historical attachment-positive and top-eight filters. The eight-head bound applies to the final assignment. Do not retain an upstream filter or hidden composition-head truncation that prevents reconsidering an admitted head; version and account for every bound. The historically filtered path remains a separate control.

The new bounded assignment must be able to reconsider attachment/head selection and role label before publication. Merely choosing another span for a fixed head and fixed role is not a role-level joint treatment. Preserve multiple supported role labels where the annotation/native schema permits them; distinguish them from mutually exclusive interpretations.

Use identical candidate and alternative budgets for independent and joint comparisons. Retain the existing exact enumeration ceiling of 4,096 assignments and bounded beam width 8 unless a concrete compatibility issue requires a preregistered adjustment. Report the actual assignment space, expansions, truncation, nonneutral factors and approximation gap on small exact cases. No new optimizer family is required.

Hard constraints must express structural validity. Semantic role expectations are defeasible unless the verified frame schema makes them mandatory. Do not impose blanket one-participant-per-role rules or prohibit shared arguments. If no informative factors exist, report that limitation instead of interpreting optimizer execution as semantic reasoning success.

Commit selected and alternative event assignments as versioned native hypotheses with source, context, profile and evidence references. Python may compute proposals; the native graph must retain the information required for query, correction and restart. Alternative scores are not new independent Support.

## 5. WP03 — Test contextual width without changing the encoder

The current role feature builder uses 60 syntax/local features plus four 32-value contextual blocks. Preserve this exact implementation as the compressed control. [Role feature and fitting code][role-code].

Compare it with a readout that retains the existing native 1,024-dimensional token states for the corresponding trigger, argument, intervening-context and interaction features. Do not replace the encoder, change its layer, alter Late Chunking, or introduce cross-model rotation. Reuse identical token states and account for pooling/readout cost.

Use the same bounded regularized attachment/role model family and a maximum of three preregistered regularization choices, such as the existing 1/10/100 grid. Fit normalization and any learned transform on training only. Seed 0 is primary; seeds 1/2 may measure development stability where resource admission permits. Never select a seed from final labels.

Record identical training source, row and label hashes for the compressed/full-width pair. Resource pressure must not silently reduce only the full-width arm's cohort; either admit the matched comparison or mark it resource-blocked.

A full-width model has more input information and more parameters. Report both; a gain is not automatically a pure effect of dimensionality. At most one fixed-seed dimension-matched projection control is optional if it resolves whether coordinate block averaging is particularly damaging. No projection search is authorized.

Use a numerically stable primal/dual ridge solve appropriate to the admitted sample/feature sizes. Forecast memory and runtime before allocating large matrices. Do not silently truncate the full-width arm or substitute compressed features after admission failure. Record resource blocking honestly.

Report conditional attachment/role results, automatic trigger-to-frame results, native complete-frame quality and actual fit/inference cost separately. Identical candidate populations are mandatory for attributing readout differences. A missing or wrongly admitted trigger remains a miss in automatic evaluation even if a conditional classifier would succeed on gold triggers.

## 6. WP04 — Measure relationship decisions at matched output budgets

Keep the global relation candidate plan, cap 256 and global selected universe fixed. Reuse the frozen C14 398-feature reference and its 462-feature experimental scorer. This work package is a bounded diagnostic and acceptance comparison, not another relation-model search.

Compare both scorers under the same top-one proposal policy. If studying two alternatives, apply the same at-most-two policy and total proposal budget to both, with identical eligibility, acceptance rules and tie-breaking. Report top-one accuracy, at-most-two hit rate and end-to-end relation F1 separately. A second guess cannot be credited as a top-one quality gain.

Count directed pairs, emitted predicate triples, accepted/abstained slots, supported labels, reversed relations, wrong predicates on annotated ordered pairs and all unmatched endpoints. Reconcile native proposal readback with evaluator counts; report differences between cached proposal diagnostics and full integrated execution.

Keep relation existence/support distinct from predicate ranking. Positive-only annotations permit conditional classification and annotation-relative scoring. They do not certify unlabeled pairs as unsupported or supply a calibrated NONE class. Evidence locators remain candidates until their evidential role is verified. Preserve UNKNOWN and ABSTAIN.

If suitable independently reviewed supported/unsupported/unresolved pairs become available, evaluate existing proposals and calibrate existing scores or thresholds under a predeclared procedure. Use separate calibration/development/final splits and charge that work. Defer a newly trained relation acceptance head or feature family. Otherwise leave acceptance calibration blocked; do not create synthetic negatives and present them as reviewed support judgments.

Use separate predicate-only, acceptance-only, joint and gold-endpoint interventions. Predicate replacement preserves admission/acceptance slots and unmatched predictions; acceptance replacement preserves automatic labels. Label filtering based on incomplete gold as annotation-relative. No oracle value is an automatic result or proof of factual truth.

All experimental classifier alternatives remain hypotheses with provenance. Scope must distinguish a source-qualified assertion, quotation, question, negation, hypothetical and unresolved interpretation. A new accepted interpretation cannot manufacture an independent observation from its own model score or an existing inference.

## 7. WP05 — Verify complete structured answers and finish the runtime diagnosis

### 7.1 Replace permissive answer checks

The C14 main harness checks a final predicate-name set plus correction source, and its first-useful marker searches tool output for predicate/assertion strings. Preserve those historical measurements under their historical names. Introduce a versioned structured native query-result contract. [Main harness][main-code].

A required answer must contain the fields that the fixture or reviewed example actually specifies: event identity, directed predicate, argument/role bindings, attribution, polarity, modality, time, active evidence references and resolution state. Keep unsupported/unreviewed fields explicit. Do not flatten n-ary events into predicate names or discard qualifiers during scoring.

If an annotated required field cannot be represented or returned, count it as a missing/unsupported prediction in the applicable denominator; it is not a wildcard. Completeness masks exclude only genuinely unannotated fields.

Required authored contract checks include:

- Right predicate with reversed arguments fails.
- Right roles attached to the wrong event fail.
- Quoted, negative or hypothetical content returned as a direct positive assertion fails.
- An unresolved prefix returns an explicit unresolved state with relevant native alternatives.
- A later explicit clarification must produce the expected revised answer; permanent abstention does not pass.
- Correction withdraws affected support/derivations, retains history and preserves unrelated evidence.
- Repeated roles, coordinated participants and shared arguments survive readback and restart.

These are authored engineering/semantic-contract diagnostics, not independent contextual gold. Run every contract case through the configured native worker and query path. Exercise representative cases through actual channel ingress and main-loop tool responses within the targeted runtime matrix, and record native-only versus actual-main coverage. Do not preinsert expected semantic answers or use a detached Python graph as the answer source.

### 7.2 Separate native answer availability from delivery

Record timestamps for process/model/parser readiness, warmup stages, channel ingress, durable admission, first native query state matching the expected answer, first matching structured answer returned through the actual tool/main path, and complete main exit.

Use the same visible dialogue prefix and active evidence at each checkpoint. Later clarification must not leak backward. A pending acknowledgement or the first appearance of any predicate is not a correct answer. Use existing tool checkpoints or a bounded declared probe schedule; charge its native queries and overhead.

### 7.3 Diagnose the charged overrun

Retain the C14-compatible 240-second total batch boundary, including startup and warmup. The failed loaded warm-correction trial reached main ingress roughly 177.6 seconds after trial start; the large pre-ingress interval needs measurement. This does not establish that neural encoding caused the delay. [Runtime report][results].

Trace warmup registration, encoding, selection, role/relation operations, RPCs and harness waiting separately. Preserve the ordinary five-second tool deadline, bounded inner operations and truthful background progress. Do not retroactively pass the historical failure by subtracting warmup. Any separate steady-state service measure must have its own preregistered readiness/admission assumptions and be reported alongside total-batch time.

Reuse the failed loaded warm-correction scenario and one ordinary loaded control, with three fixed matched repetitions each for the reference and the selected Cycle 15 runtime profile. If the selected operational profile is identical to the reference, deduplicate identical runs explicitly. Retain the existing controlled CPU load; do not expand the full 24-cell factorial matrix. Include the required fresh/evicted inference check separately and state cache conditions.

Every noncancelled normal admitted job must complete its required native work, all planned calls must occur, and actual main execution must exit cleanly within the locked batch budget. Unexpected unavailability, missing calls or incomplete main exit fails the gate even when native jobs are terminal. Planned correction cancellations are checked separately.

Preserve all failed/interrupted attempts and cleanup tails. Repair monitoring so transient filesystem observations are recorded with their errors and a declared recovery/failure policy; never treat missing samples as zero use. Verify supervised children are terminated or reconciled and incomplete counters remain visible. Add targeted fault checks for monitoring loss and lost publication acknowledgement without launching a new resource-harness research project.

## 8. WP06 — Make the existing annotation packet ready for independent review

Reuse the immutable Cycle 14 packet and its importer, schema and prefix-isolated native evaluator. It contains 300 distinct MultiWOZ dialogue source groups: 180 training, 30 calibration, 30 development and 60 final; final contains 40 messages and 20 sequences. Reviewed count is currently zero. [Manifest][annotation-manifest], [guide][annotation-guide].

Do not regenerate the packet or change its split to obtain easier results. Audit whole-source and prefix/near-duplicate exposure before confirmatory use. Keep the final split sealed from model and threshold selection. All items come from one task-oriented corpus; delivery does not establish broad semantic coverage.

Prepare a small blinded training/development pilot handoff, targeting 20 messages and 10 sequences where the existing split permits. Include annotation instructions, source/license/provenance, the exact review form, an import command and an adjudication template. Make the handoff readable to a human without requiring repository internals.

Audit coverage of ambiguity, explicit nonlinks, event/role direction, quantities/time, negation, attribution, modality, unsupported relationships, corrections and genuinely unresolved prefixes. Coverage tags produced by a model are tentative sampling aids, not gold labels. Report absent phenomena; do not author replacements and call them natural independent cases. A new corpus is a separately justified data addition, not an automatic scope expansion.

If independent reviews are available, import them with reviewer provenance, retain disagreement and acceptable alternatives, and double-review the held-out quality set before making confirmatory claims. Use only visible prefix information. Distinguish instance identity, concept membership, source support and world truth. Missing annotation remains unknown through completeness masks.

Update the native projection adapter to use the lossless readback contract from WP01. A supported relationship query must verify appropriate active assertion/evidence and scope, not merely find a classifier Proposal. Preserve immutable original labels and keep schema projections separate from blind first-pass judgments.

If no reviewers are available, complete the handoff and report the exact remaining human action. Do not contact reviewers, purchase labels, self-certify agent-generated annotations or mark reviewed counts as nonzero without evidence. Calibration, independent graph/query quality and real task utility remain blocked.

## 9. Data and statistical protocol

Audit data availability before fitting. Reuse legitimate training material with an exposure ledger; do not discard it merely to call every cycle fresh. C14's 54 UP final groups and all previously exposed Re-DocRED sources are regression material. Preserve upstream splits, dialogue/source grouping, duplicate controls and annotation-domain masks.

For fresh semantic confirmation, target 96 genuinely untouched source groups where available and require at least 30 independent groups. Lock the actual availability and planned comparisons before work. If that minimum cannot be met, publish regression/exploratory estimates and mark fresh confirmation `UNAVAILABLE_FRESH_COHORT`. Do not split documents into artificial independent samples or relabel exposed finals.

Train/development comparisons remain executable when fresh confirmation is unavailable. Use them to diagnose mechanisms and choose a bounded implementation, while keeping production defaults off. Do not imply that changing a bootstrap seed restores independence.

Commit the protocol, corrected evaluator, baseline profile, admitted candidate policies, feature/model contracts, resource plan, selection rule and gate code before final access. Freeze selected models, thresholds and source/asset hashes before opening final labels. No post-final semantic retuning.

Use paired source/dialogue-level bootstrap with 10,000 resamples and seed 15. Preregister a five-endpoint component family: usable event–head candidate recall, argument attachment F1, role F1, complete-frame grouping F1 and relation macro F1. State the multiplicity correction, such as two-sided alpha .05/5. Gain gates require the point threshold and adjusted lower bound above zero; noninferiority requires the adjusted lower bound above the negative margin.

Report micro and macro values with their own denominators and intervals. Recompute pooled counts within source resamples for micro estimates. Retain failed inputs, unmatched endpoints, capped candidates, abstentions and unresolved cases in their declared populations. Do not bootstrap tokens/heads as independent sources.

Select the primary semantic treatment by development complete-frame grouping F1, subject to argument and role F1 not dropping more than two points and all resource/native contracts passing. Break ties by role F1, fewer changed stages and lower measured cost, in that order. The operational reference remains eligible. Do not select among final results or report reference retention as a semantic gain.

Choose the strongest reference comparator on development grouping quality from the declared frozen controls using the corrected evaluator, and freeze that choice before final access. Show the operational reference separately even when another control is stronger. Do not choose the comparator by final scores.

Cycle 15 deliberately makes complete-frame grouping its primary semantic gain endpoint. A role-only improvement remains useful secondary evidence and must be reported, but does not establish a complete-proposition gain. This new preregistration does not change any earlier cycle's gate or verdict.

Independent graph/query and selective-commitment evaluations have a separate preregistered family if reviewed labels arrive. Calibrate thresholds only on calibration/development data. Use a one-sided 95% precision lower bound accounting for source dependence; report identity and relationship commitments separately. Unreviewed and unresolved cases cannot be converted into convenient negatives.

## 10. Locked gates and interpretation

| Gate | Required result and scope |
|---|---|
| Readback fidelity | Exact recovery of all representable gold event/role/participant structures and relevant scope/support; evaluator-only repair leaves predicted native state unchanged |
| Argument ledger | Complete stage accounting for labeled triggers, attachments and roles; no silent cap/type/projection losses or denominator changes |
| Admission improvement | At least +5 percentage points usable event–head candidate recall at the same cap, with positive adjusted gain bound on a fresh cohort; registration and trigger population held fixed for this attribution |
| Complete-frame quality | At least +5 points grouping macro F1 versus the strongest matched locked reference, with positive adjusted gain bound; argument and role F1 noninferior within two points |
| Width/assignment claims | Matched candidates, labels, budgets and available hypotheses; report negative results and parameter/cost differences; no gain required to complete the comparison |
| Relation comparison | Matched top-one/top-two and total proposal budgets, explicit native/evaluator count reconciliation; fresh improvement unavailable without untouched sources |
| Structured native answers | All required authored argument/event/scope/correction checks pass; unresolved then explicitly clarified cases handled correctly; historical substring/predicate-set checks cannot substitute |
| Runtime completion | All targeted normal runs complete every planned call and clean main exit within the unchanged 240-second boundary; every recorded ordinary tool call within five seconds; all attempts retained |
| Native integrity/parity | Same-profile worker/offline parity, version guards, idempotent replay, uncertain-commit reconciliation and exact restart/rebuild under declared exclusions |
| Independent semantic quality | Only with suitable reviewed data: +5 points each on locked graph and supported-query measures; selective precision lower bound at least 80% with coverage at least 20% of fixed eligible cases |
| Annotation handoff | Existing packet preserved, phenomenon audit, blinded pilot materials, importer/projection checks and actual reviewed counts delivered |

The admission gate and complete-frame gate answer different questions. A larger usable candidate pool alone does not pass contextual proposition quality. Component UP grouping remains predicate/head supervision, not full independent scope understanding. Calibration of existing relation scores, if admitted with reviewed labels, needs its own locked matched precision/coverage evaluation; otherwise calibration stays blocked.

Keep global mention selection and selected-identity policies frozen and verify their intended outputs on identical regression inputs. Document any necessary behavioral dependency explicitly rather than attributing an unintended change to the role treatment.

An authored unresolved fixture must eventually resolve when explicit adequate clarification arrives. Refusing every commitment, returning pending forever, or preserving only predicate names cannot pass the appropriate quality/progress gate. Fixture success is not a population reliability estimate.

Failed semantic gates are valid results. Correct labeling of unavailable evidence is also required. Do not expand budgets, datasets or model families after failure to manufacture a passing cycle.

## 11. Resources and execution sequence

Use the existing pinned local runtime, encoder, parser and verified model assets. Default admission ceilings remain 16 GiB aggregate registered RSS, 6 GiB new Cycle 15 artifacts, at least 20 GiB free disk, five-second maximum retained sampling gaps, existing bounded inference threads, four hours of neural work and eight hours of numerical work. Lock absolute windows before substantive jobs; no reset after interruption. Reserve at least 20 minutes for verification and publication.

Forecast full-width matrices and the targeted runtime repeats on a small development pilot. Reuse compatible token states and count new pooling/readout work separately from encoder forwards. Record parameter count, input dimensions, fit/solve time, native RPCs, candidate/assignment expansion, startup/warmup/queue time, storage and all failures. Report missing counters explicitly. $0 paid spend is not zero local compute cost.

Execute in this order:

1. Baseline tests, data/asset audit, corrected native evaluator and complete argument ledger.
2. Bounded admission comparison, matched compressed/full-width fits and genuine alternative-role assignment on development.
3. Matched relation diagnostics and annotation pilot handoff; import reviews only if actually available.
4. Freeze decisions, run admitted final/regression evaluations, structured-answer fixtures and targeted actual-main tests.
5. Fresh-checkout reproduction, failure/resource reconciliation, reporting and publication.

Optional controls are subordinate to native fidelity, the main causal comparisons and verification. Do not repeat historical broad alignment, storage growth, optimizer or model grids.

## 12. Deliverables, verification and publication

Create `docs/semantic-perception/cycle-15-{protocol,architecture-audit,atom-contract,results,package-matrix,reproduction}.md` and the following machine-readable evidence, using established repository equivalents where appropriate:

- Corrected evaluator contract, legacy/corrected baseline scores and native gold-readback receipts.
- Per-source argument/role loss ledger with first-failure and overlapping-reason counts.
- Data/exposure, representation, candidate, model, selection/calibration and effective-profile locks.
- Admission, feature-width, assignment and matched relation comparison records, including failed/unavailable cells.
- Native structured-answer expectations/results and distinct availability/delivery timestamps.
- Targeted runtime attempts, startup/warmup/main breakdown, monitor/cleanup receipts and finite-completion outcomes.
- Annotation pilot handoff, phenomenon coverage audit, immutable import/projection validation and reviewed status.
- Statistical gates, validation, neural/resource ledgers, failure census and artifact hashes.

Keep private/licensed text, weights, feature arrays, reviewer identities, labels whose redistribution is restricted, and journals outside Git. Publish permitted fixtures, manifests, aggregate/per-source numeric evidence and hashes. Preserve all earlier reports.

Run the meaningful full test suite from a fresh detached checkout. Verify same-profile native parity, actual selected main execution, correction/retraction, restart/rebuild, cache-disabled inference, selected numerical refits and source/corpus hashes. Fresh source checkout with reused assets is not an independent installation. Test identified semantic/runtime risks; do not inflate test counts with implementation-mirroring assertions.

Deterministic raw scores retain their applicable `1e-10` tolerance; encoder padding retains its separate locked `1e-5` tolerance. Rebuild exclusions remain limited to declared transaction hashes and operational timing telemetry. A new substantive native record requires explicit contract treatment, not silent exclusion.

Commit semantic implementation and locks before final evaluation. Post-freeze reporting/compatibility fixes require separate provenance and verification. Changed semantic behavior invalidates affected frozen estimates and requires a newly locked evaluation. Never rewrite a historical lock to make new source code appear identical.

Push the verified research branch to `fork` without force. Verify local HEAD, remote Git and GitHub API SHAs agree and finish with a clean tree. Keep defaults and permanent promotion off.

The final report must state: which actual profile ran; where arguments were lost or recovered; whether full-width evidence and role alternatives helped under matched conditions; whether complete native propositions/answers improved; whether the targeted runtime completed; what independent evidence exists; and the exact revisions, limits, costs, failures and reproduction scope.

**Definition of done:** a measured, native Iter perception path with faithful graph readback, explicit argument admission, meaningful role alternatives and correctly tested contextual answers, plus an actionable independent review handoff. Engineering completion and a larger hypothesis set do not establish contextual understanding.

## 13. Pinned sources

These references use the published Cycle 14 revision. Inspect the corresponding local code before modifying it; the references identify verified starting points rather than invented APIs.

- [Cycle 14 results][results], [protocol][protocol], [validation][validation].
- [Architecture audit][architecture], [gate definitions and outcomes][gates].
- [Role candidate/features/model code][role-code], [registration kinds][registration-code].
- [Integrated attachment/role path][integrated-code], [joint span/role path][joint-code], [bounded assignment solver][solver-code].
- [Gold readback audit][readback-audit], [native error audit][error-audit].
- [Actual main-loop harness][main-code].
- [Annotation manifest][annotation-manifest] and [review guide][annotation-guide].

[results]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-results.md
[protocol]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-protocol.md
[validation]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-validation.json
[architecture]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-architecture-audit.md
[gates]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-gates.json
[role-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/perception/role_evidence.py
[registration-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/perception/registration_lattice.py
[integrated-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/perception/integrated_grounding.py
[joint-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/perception/joint_grounding.py
[solver-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/perception/joint_constraints.py
[readback-audit]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-gold-readback-audit.json
[error-audit]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-native-error-audit.json
[main-code]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/experiments/semantic/cycle14_agent.py
[annotation-manifest]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-annotation-manifest.json
[annotation-guide]: https://github.com/machieke/iter/blob/1e31771663d97d7bea89ddf5238a141cf2b51b28/docs/semantic-perception/cycle-14-annotation-guide.md
