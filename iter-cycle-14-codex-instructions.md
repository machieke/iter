# Cycle 14 — Supported Contextual Propositions in the Actual Iter Loop

## 1. Mission and repository contract

Implement, evaluate, document, commit and publish Cycle 14 in `machieke/iter`, branch `research/semantic-perception`, using the verified `fork` remote. Start from published Cycle 13 commit `b943f1379880fb32105060ecd572a5e41ac2e152`. If the branch has advanced, inspect and preserve the intervening work; record the actual base and retain the pinned Cycle 13 comparison. Read applicable repository instructions before editing. Do not reset unrelated changes or force-push.

The objective is to turn natural-language messages into native AtomSpace occurrences, concepts, referent hypotheses, events and contextual relationships that the actual Iter anytime agent can query and revise. Cycle 14 must connect the successful Cycle 13 components to the actual execution path, improve the semantic evidence used to compose propositions, and deliver an actionable independent annotation workflow.

Complete authorized local implementation, experiments, verification and publication without stopping for routine permission. Keep experimental defaults off, identity links reversible and permanent ontology promotion disabled. Use existing pinned local assets. Paid API/GPU use, external annotation purchases, contacting reviewers, deployment, and transmission of private data are outside this brief.

Three primary workstreams:

1. **Runtime:** establish an explicit integrated reference and make it execute responsively through actual Iter under controlled load.
2. **Semantics:** improve argument attachment, role assignment and relationship evidence with a bounded set of learned comparisons.
3. **Evaluation:** prepare a blinded annotation packet, import contract and native graph evaluator; use independently reviewed labels when available.

Preserve high-recall registration, Late Chunking, native semantic authority and the existing representation contract. Keep broad embedding/alignment sweeps, new ontology-discovery features, new archival systems and additional optimizer families deferred.

## 2. Evidence to read and baseline to preserve

Read the pinned Cycle 13 results, protocol, selection and encoder locks, atom contract, architecture audit, error analysis, identity diagnostics, validation, compatibility repair and reproduction guide. Inspect the actual worker, native service, `semantic_atoms` tool, context injection and main-loop harness. Relevant starting paths are listed in section 13.

Cycle 13 reported these matched component results; they are historical observations, not Cycle 14 targets or estimates:

| Measure | Matched control | Selected Cycle 13 result |
|---|---:|---:|
| Mention precision / recall / F1 | 16.83 / 87.47 / 27.97% | 38.35 / 84.92 / 52.00% |
| Identity macro pair F1 | 19.21% | 34.99% |
| Identity micro pair precision | 11.95% | 36.43% |
| Relation candidate macro recall | 21.45% | 48.16% |
| Relation macro F1 | 2.02% | 5.87% |
| Composition argument / role / grouping F1 | 44.31 / 37.74 / 16.80% | 44.23 / 37.69 / 16.80% |

The relation gain was positive but missed its locked five-point target. Independent and joint composition produced the same scores. There was no newly trained contextual role classifier. Final evaluation contained 36 Re-DocRED and 96 UP source groups; independently reviewed contextual gold remained 0/200 messages and 0/100 sequences. The main-loop scenario missed two ordinary five-second tool deadlines under concurrent workload, while native integrity and isolated retries passed. [Results][c13-results], [gates][c13-gates], [architecture][c13-architecture].

Keep revision attribution explicit:

- Published starting point: `b943f1379880fb32105060ecd572a5e41ac2e152`.
- Frozen component evaluation: `cfe32f08e416c0a25f2dcbb25f991e5605c3c864`, with 346 tests in the recorded fresh checkout.
- Subsequent cache compatibility repair: `58ac527803e23a166272e42fa19a01fd4f64bd90`, with 347 tests in its recorded checkout.

Reproduce the published 347-test baseline in a clean checkout. Use the original frozen revision for exact historical component reproduction where required by its source guard. Never rewrite an old lock to accommodate changed code. The repaired starting point enforces the existing 4,096-vector cache bound; preserve that behavior. [Validation][c13-validation], [reproduction][c13-reproduction].

## 3. WP01 — Establish the integrated reference and execution contract

### 3.1 Resolve component-specific configurations

The Cycle 13 selection lock contains component-specific settings. Its actual main harness uses `selector="none"`, lazy neighborhoods and lexical identity, while the component experiments use the settings below. Therefore, a single previously validated winning pipeline must not be assumed. [Selection lock][c13-selection], [main harness][c13-main].

| Component | Frozen reference setting |
|---|---|
| Registration | Existing high-recall lattice, cap 512, stable occurrence identities |
| Mention selection | `context-0`, greedy, budget 64, factor 0.25 |
| Composition | Separate syntax-selection policy, budget 64, joint assignment; independent assignment tied in development |
| Identity | `selected`, antecedent bound 16, uncalibrated |
| Relation candidates | Global plan, cap 256, bounded per-anchor dispatch |
| Predicate classifier | Selected 398-feature linear model |
| Encoder | Exact pinned Cycle 13 encoder/tokenizer/layer/window/pooling contract |

Verify the two selected artifact hashes from the lock:

```text
.semantic/cycle-13/selector-fits/context-0.npz
SHA-256 c9a42fa984dabc54db9a998daf863e989d4f4946aee209abfbb061becf30bf81

.semantic/cycle-13/relation-fits/linear.npz
SHA-256 f2b16d78b3c868304e9b805f73bfdf5091a8f4486dfd2ca381c49091461d1345
```

Create a versioned integrated reference manifest. Preserve separate role-local candidates where the component protocol requires them. Document any reconciliation between contextual mention selection and syntax-based role selection before development comparisons. A necessary reconciliation creates a newly measured integrated reference; it does not inherit historical component scores.

Retain two distinct controls: exact component reproduction and this integrated runtime reference. Use the latter as the matched baseline for new end-to-end comparisons. Do not label the simpler no-selection main harness as the selected reference.

### 3.2 Validate requested and effective configurations

Provide strict validation for the explicitly requested integrated profile. Validate required fields, unknown keys, relative paths, model hashes, finite parameters, feature dimensions, encoder compatibility, representation identity and configured bounds before semantic processing. Resolve nested asset paths relative to the configuration file consistently. Exercise startup from a different working directory.

Missing or incompatible required assets must produce an explicit configuration/unavailability result. Do not silently substitute syntax scoring, no selection, a different model, zero contextual features or omitted predicate scoring. A cheap diagnostic profile may remain available under its own name and receipt.

Record the effective loaded configuration and artifact hashes as non-support metadata. Attach its identity to operation contracts and include it in worker, refinement and native readback receipts. Read tools must obtain this identity from the executed/native configuration, not infer it from a newly constructed default pipeline. Read-only inspection must not reload models or become a second semantic execution path.

### 3.3 Verify completed-state parity

Compare actual configured worker/main execution with offline execution of the same reconciled integrated reference on identical messages, source/context versions and available evidence after complete refinement. Verify historical component reproduction separately; do not require a union of outputs from incompatible historical component settings. Compare registered IDs, selected/deferred states, role-local activations, tentative identity links, ordered relation pairs, predicate proposals, provenance, scope and numerical scores. Use actual native queries for the runtime side.

Declare normalization rules before testing. Preserve exact semantic identity and existing numerical tolerances where applicable: raw deterministic scores at `1e-10`; encoder padding/inference has its separately locked tolerance. Exclude only declared operational telemetry and transaction hashes, never hypotheses or support. Different scheduling may change partial states; it must not silently change the completed result of a fixed profile on an identical source/context version and chronological evidence prefix. Preserve dependency order where message order changes the meaning.

Include fresh inference, cache reuse, cache eviction/restoration, interleaved sources, replay and restart. Missing assets or an unsupported reconciliation are explicit blocked cells, not permission to weaken parity.

## 4. WP02 — Make actual main-loop refinement responsive and resumable

### 4.1 Diagnose the whole call path

Trace arrival, ingress, queue wait, process/model startup, parsing, encoding, selection, role/relation scoring, native RPCs, publication and response delivery using monotonic timestamps and correlated request/job/operation IDs. Account for startup outside the current per-job budget.

The pinned code contains timeout inconsistencies worth investigating: refinement synchronously invokes `worker --once` with a 30-second subprocess timeout, `AtomClient` defaults to 40 seconds, and context injection uses two seconds per RPC. The recorded ordinary tool deadline is five seconds. These are concrete risks, not an established explanation for the observed failure. Measure before attributing the cause. [Refinement tool][refine-tool], [worker][atom-worker], [native client][atom-service], [context injection][integration].

### 4.2 Implement coherent budgets and truthful deferral

Preserve the ordinary five-second tool deadline. Propagate remaining caller time through bounded synchronous work and RPCs. Bound aggregate context-injection work, not only each individual call.

If expensive refinement cannot complete within that deadline, use durable bounded submission to the existing persistent worker and return a truthful pending status. Prefer existing ingress/lease and native Work mechanisms. Keep one native semantic authority.

Required behavior:

- A pending acknowledgement identifies the job, source/context version and effective profile. It does not claim semantic completion or count as a useful answer.
- Heavy work resumes through bounded native operations. Record progress, queue age, marginal cost and remaining work; repeated budget exhaustion must not endlessly restart the same expensive phase.
- Apply admission control and fair service across sources. A workload that cannot be admitted receives an explicit bounded deferral/unavailability result.
- Separate tool-response timeout, job cancellation, lease expiry and source revision. Define when accepted background work may continue after the acknowledgement returns.
- Cancellation and stale-version guards prevent invalid publication. Preserve already valid partial state, correction tombstones and unrelated support.
- Reconcile an uncertain native publication outcome. A timeout after commit but before acknowledgement must not cause duplicate evidence or an assumption that nothing committed. Reuse transaction receipts and idempotent replay.
- Account for model loading, background work, failed attempts, repeated deferrals and shutdown. Short acknowledgements must not hide unbounded computation.

### 4.3 Test the selected pipeline under reproducible load

Lock an idle and a controlled concurrent-load profile after a small development pilot. Specify available CPU, thread limits, message sizes/arrival order, concurrent sources, background work, cache state and the finite completion budget. Bound contention within the resource contract.

Run at least 12 complete actual-main executions per load profile, with warm and fresh-process startup represented and randomized/counterbalanced order. Include ordinary ingestion/query, multi-turn refinement, in-flight correction and restart/replay. Reuse pinned assets explicitly; distinguish process cold, parser cold, feature-cache cold and OS-cache state. Forecast the matrix before starting and record any resource-blocked cells.

Report every tool call, deadline miss, acknowledgement, cancellation and pending/completed job. Report p50/p95/max with sample counts; do not infer production tail reliability from a small fixture sample. Measure first useful supported query, final quality, eventual completion and starvation. Lock a finite batch-drain budget before measured runs. Every noncancelled job in the preregistered admissible normal workload, with valid available assets, must reach its expected completed native result. Unexpected unavailability or execution failure fails the progress gate. Only declared fault, cancellation or admission scenarios may pass by reaching their specifically expected terminal unavailable/cancelled states; score them separately. Count unresolved or failed messages in quality denominators.

Keep response deadlines, eventual progress and semantic integrity as separate gates. Retain the failed loaded attempts even if isolated reruns pass. Do not lengthen deadlines or reduce the reference profile after final access to obtain a pass.

## 5. WP03 — Improve argument attachment and contextual role evidence

First audit the path from registered argument heads to local frames, attachment, role labels and native propositions. Account for trigger misses, candidate omissions, span/head mismatch, wrong event attachment, wrong role, grouping and unsupported schema separately. Revisit the historical MISC/TIME/NUM suppression pattern without tuning on exposed final examples.

Introduce one bounded learned attachment/role scorer using existing source token states and parser features. Compare these development arms with matched supervision and candidate universes:

1. Frozen strongest matched composition reference.
2. Learned scorer with syntax/local features.
3. The same scorer with contextual trigger, argument and intervening-evidence features.

Keep the model small: a regularized linear/bilinear scorer or comparably bounded local classifier is sufficient. Lock at most three regularization choices and seeds 0/1/2. Use seed 0 as the preregistered primary fit and other seeds as stability checks, or preregister another selection rule before fitting; do not choose a final winner after seeing final labels. Reuse contextual states; separately charge any extra encoding.

Predict attachment and role separately where their supervision permits. Preserve predicate/frame-specific roles and explicit mapping coverage. ARG0/ARG1 must not become universal Agent/Patient aliases. Allow multiple arguments, missing roles, unresolved attachment and multiple plausible frames. Role-local activation may use registered arguments outside the global selected set, with a bound and explicit provenance.

Verify annotation scope before treating absent argument labels as negatives. UP head supervision is not full-span gold. Preserve UNKNOWN outside the annotated domain. Do not supply gold triggers, entities, frames or roles to the automatic final path.

Use the existing bounded joint composer only after comparing independent assignment with the same learned scores. This isolates improved evidence from search. A joint arm that remains identical or worse is a valid negative result; do not expand solver families.

Report trigger, argument admission/attachment, role and complete-frame grouping separately. Include stage-specific gold substitutions and a representable-gold native serialization/readback check. Track every unsupported role, missing span and projection loss. Gold-oracle losses require an explicit loss ledger; they must not be blamed on the learned model or removed from end-to-end denominators. Clearly label interventions that also change the candidate population.

Evaluate actual native propositions and role bindings, including direction and source scope. A detached classifier score alone does not establish a composition improvement.

## 6. WP04 — Separate relationship support, predicate and scope

Keep the integrated reference candidate plan fixed: global cap 256, the same source-selected universe and bounded neighbor mechanism. Retain the frozen linear classifier. Add at most one contextual evidence scorer/model family, with a small preregistered regularization grid and matched training resources. Do not create a new candidate-budget sweep.

Represent and evaluate separately:

1. Candidate-pair admission.
2. Evidence for a relation in the available source/context.
3. Predicate, direction and argument roles.
4. Polarity, modality, time and attribution.
5. Publication as an unverified proposal or an explicitly qualified source-supported interpretation.

Use endpoint states, predicate/context features and bounded evidence spans from the existing contextual encoding. Record actual evidence pointers. A convenient connecting sentence is not automatically supporting evidence. Handle multiple valid predicates per pair where the annotation schema allows them.

With positive-only labels, improve conditional predicate ranking and report annotation-relative end-to-end scores. An uncalibrated abstention policy may be selected on development and evaluated as such. Missing relations are not certified negatives; do not fit or claim a calibrated existence/NONE head from them.

If independently reviewed supported/unsupported/unresolved pairs are available in properly separated training/calibration splits, fit the same bounded model's support/abstention component and evaluate it separately. Otherwise mark that component blocked and retain UNKNOWN/ABSTAIN proposals. This must not block executable positive-only comparisons or native integration.

Correct the oracle analysis. Report separately:

- Predicate replacement while preserving the original admission/acceptance policy.
- Support/acceptance replacement while retaining automatic predicate predictions.
- Their joint replacement.
- Gold endpoints as a distinct intervention.

The Cycle 13 `gold-predicate` path also removed unlabeled pairs from predictions; its score combined filtering and labeling information. Preserve it as historical evidence, but do not describe it as a pure predicate ceiling. On incomplete annotations, label new support oracles as annotation-relative; genuine existence requires reviewed labels. [Relation evaluation code][relation-evaluation].

Keep classifier scores and predicate proposals separate from Support. Any source-supported proposition must retain the actual source, scope, evidence pointers, interpretation status and dependence on prior evidence. Do not promote similarity, a model prediction or a PLN-derived conclusion into a fresh independent observation. A quoted or attributed claim does not become an unconditional world fact.

Primary metrics: candidate recall, conditional positive predicate accuracy, annotation-relative relation macro F1, directed/multilabel error counts and measured cost. Measure accepted-claim precision/coverage and evidence/scope correctness only where suitable independent labels exist. Report all unverified predictions rather than quietly removing them from denominators.

## 7. WP05 — Deliver the independent annotation workflow

Treat annotation availability as an early dependency audit and a concrete deliverable. Inspect authorized local artifacts and the licenses/schema of available public corpora. Do not assume reviewers, paid services or private conversation data are available.

Prepare a corpus-backed, review-ready queue toward the existing goal of 200 standalone messages and 100 multi-turn sequences. Populate it with eligible available sources and report exact counts and shortfalls. Do not invent natural messages to fill a quota or count authored fixtures as independent evaluation. Separate authored examples used to explain the guidelines.

Deliver all of the following even if no human review can be completed during this cycle:

- An annotation guide with positive, unsupported and genuinely unresolved examples.
- A manifest of source/license, source-group identity, text hash, chronology, exposure status and intended split.
- A JSONL or equivalent schema, a small reviewable table export, and an importer/validator.
- A blinded first-pass view that hides model predictions, confidence and preferred graph.
- Reviewer provenance, disagreement and adjudication fields; independently double-review the held-out quality set before making confirmatory claims.
- A native-graph evaluation adapter with expected query answers, evidence and acceptable ambiguity.

Required labels cover occurrence spans and types; entity/instance versus concept identity; same-referent and explicit nonlink cases; events, triggers, argument attachment and roles; relationship support and predicate; attribution, negation, modality and time; unresolved alternatives; authorized corrections and affected support; and task/query answers at specified dialogue prefixes.

Use the repository's offset convention and verify Unicode/span roundtrips. Support partial annotation masks so unreviewed content remains unknown. Reject dangling references, inconsistent versions, impossible spans, split overlap and reviewer-provenance omissions. Preserve disagreements; do not force a single interpretation when the source is insufficient.

Each online example must expose only context available at its evaluation prefix. Later turns may resolve ambiguity but must not leak into earlier encoding, candidate generation, scoring or expected-answer evaluation.

The annotation packet and validator can pass their engineering acceptance independently. Without completed independent review, contextual calibration, full-graph quality and independent task utility remain `BLOCKED_ANNOTATION`. Report the next external action needed, but finish the packet and all authorized work first. Do not contact annotators or buy labels under this brief.

## 8. WP06 — Preserve native semantics, correction and useful partial states

Use the actual journaled PeTTa contextual space as semantic authority. Retain the existing separation between source occurrence, concept, discourse referent, event instance, relation hypothesis, assertion and evidence. SQLite remains ingress/lease state; caches and indices remain rebuildable. Preserve source text as quoted data, outside executable `&self`.

Selected/deferred status is attention, not truth. Identity links remain tentative, with NIL/UNKNOWN alternatives and no transitive unconditional unions. Source-supported assertions are qualified interpretations, not calibrated posterior probabilities. PLN strength/confidence remains distinct from perceptual confidence.

Preserve idempotent transactions, source/context/configuration guards, cancellation, correction tombstones, dependent-support retraction and exact restart/rebuild. Switching profiles must not reinterpret existing evidence silently; version new work and invalidate incompatible pending results.

Exercise the selected reference and Cycle 14 treatments with a compact native scenario set:

1. Jaguar/bank ambiguity, delayed clarification and an explicitly unresolved prefix.
2. Same-name different entities and cross-sentence references without forced equality.
3. Active/passive equivalence, role reversal, missing arguments and genuinely different nominalized events.
4. Quantities/time or nested phrases needed for a proposition despite global mention suppression.
5. Negation, questions, hypothetical statements and attributed disagreement.
6. Authorized correction while work is in flight, plus unrelated-source preservation.
7. Interleaving, cache eviction, restart, duplicate replay and lost publication acknowledgement.
8. A useful native query and an informative PLN derivation whose support is withdrawn and recomputed after correction.

Assert actual native deltas, support dependencies and query results. Authored scenarios validate mechanics only. Test lookup and existing reasoning on identical evidence; no new PLN inference algorithm or broad scheduling comparison is required.

## 9. WP07 — Data, selection and evaluation discipline

Audit fresh-data availability before fitting. Reuse legitimate prior training material where appropriate, with an exposure ledger and consistent labels. Do not unnecessarily discard all earlier training data. All previously exposed final populations are regression material for Cycle 14, not fresh confirmation. Keep fresh final sources disjoint from training, calibration, development and prior exposure, preserving upstream partitions and duplicate/near-duplicate controls.

Target 96 fresh component source groups per relevant final cohort where available; require at least 30 independent groups for the primary new semantic comparisons. Record availability before committing the protocol. If the requirement cannot be met, retain the locked target, report exploratory estimates and mark confirmatory evidence unavailable. Do not split one document/dialogue into nominally independent groups to inflate counts.

Keep training, calibration, development and final labels separate. Freeze the protocol, reference reconciliation, model/feature choices, score thresholds, source/encoder hashes, selected treatment, timing boundaries and gate code before opening final labels. Historical component scores cannot substitute for a matched runtime baseline.

Use a bounded comparison set: integrated reference, role-only treatment, relation-only treatment, and a combined treatment only when both stages execute and their development evidence justifies it. Select the primary treatment using development alone. Keep syntax/context and joint/independent ablations primarily on development. Record all tried choices and negative results.

Use paired source/dialogue-level bootstrap with 10,000 resamples and seed 14. Preregister multiplicity correction for the primary semantic family: mention precision, mention recall, identity macro pair F1, argument F1, role F1, grouping F1, relation candidate recall and relation macro F1. Compute separate, appropriately labeled intervals for pooled micro estimates when reported; do not attach a macro/source-mean interval to a micro headline.

For independent selective commitment, preregister a one-sided 95% precision lower bound that accounts for source/dialogue dependence, with thresholds selected only on calibration/development data. Report identity and relation commitments separately with fixed eligibility denominators. If independent graph/query evaluation becomes available, lock its multiplicity treatment before final-label access.

Report absolute metrics, paired differences, denominators, intervals, source-level errors, failed inputs, abstentions and unavailable cases. Point gains must meet the specified threshold and their multiplicity-adjusted lower bound must exceed zero. Noninferiority requires the adjusted lower bound above the negative margin. Do not retune thresholds or reinterpret a failed target after final access.

## 10. Locked acceptance gates

Lock these before final evaluation. Engineering completion, semantic gain, and independent contextual validity are separate outcomes.

| Gate | Required result |
|---|---|
| Configuration and reference parity | Effective profile and asset contracts verified; declared completed native outputs match the corresponding reference; no silent fallback |
| Tool deadlines | No ordinary five-second tool deadline misses in the complete preregistered idle/loaded fixture matrix; all attempts retained |
| Progress and recovery | Every noncancelled normal admitted job completes its expected native result within the locked batch budget; unexpected unavailability fails; separately declared fault/admission fixtures reach their expected states; no starvation, repeated unbounded restart or duplicate support |
| Native integrity | Zero fixture violations for scope/source isolation, correction, stale publication, cancellation and replay; exact semantic restart/rebuild under declared exclusions |
| Preserve selection and identity | Mention precision, mention recall and identity macro pair F1 noninferior to the matched integrated reference within two percentage points |
| Composition improvement | At least +5 points role or grouping macro F1, with positive adjusted gain bound; other declared argument/role/grouping endpoints noninferior within two points |
| Relation improvement | At least +5 points annotation-relative relation macro F1 with positive adjusted gain bound; candidate recall noninferior within two points at the same cap |
| Independent selective commitment | Only with suitable reviewed labels: conservative precision lower bound at least 80% with coverage at least 20% of the declared eligible population; zero acceptance cannot pass |
| Independent contextual graph/query quality | Only with independently reviewed full-context labels: +5 points each on preregistered graph and supported-query measures against the matched reference |
| Annotation delivery | Guidelines, source queue, schema, validator, blind export/import, provenance and graph evaluation adapter complete; reviewed-count shortfall explicit |

The five-second and zero-violation gates are finite engineering tests, not population reliability/safety estimates. Do not claim useful anytime quality from acknowledgements alone. Independent utility remains unproven without labeled tasks.

Preserve the pinned Late Chunking contract and verify required fresh-inference/cache checks. Charge additional forwards and report regression if new semantic features cause them; no new isolated-encoding benchmark sweep is required. Do not conflate invariant preservation with a new semantic gain.

When a gain gate fails, retain the result and publish the error decomposition. Do not automatically expand models, search algorithms, datasets or budgets. If human annotation is unavailable, complete the runtime, component and annotation-delivery work and report the remaining gates as blocked.

## 11. Resources and execution order

Use the existing resource harness and preserve complete accounting. Default admission ceilings: 16 GiB aggregate registered RSS, 6 GiB new Cycle 14 artifacts, at least 20 GiB free disk, monitoring gaps at most five seconds, existing bounded inference threads, four hours of neural work and eight hours of numerical work. Lock actual absolute windows before substantive jobs; never reset them after failure. Reserve at least 20 minutes for final verification and reporting.

Pilot a small development batch before forecasting the real selected-runtime matrix. Reuse existing model assets and compatible caches, but include fresh inference in verification. Count forwards, tokens, pooling, candidate scans, native RPCs, CPU/wall time, startup, queue wait, storage and failures. Separate elapsed makespan from overlapping job sums. Report local unmetered work and costs separately from $0 paid spend.

Execution priority:

1. Baseline, asset/data audit, protocol and review-ready annotation schema/queue.
2. Strict integrated configuration, native parity and deadline/progress diagnosis.
3. One bounded role scorer and one bounded relation-evidence scorer, with development comparisons.
4. Freeze, matched final evaluation, loaded runtime verification, annotation import if available.
5. Fresh-checkout reproduction, reports and publication.

Keep independent annotation preparation moving alongside implementation. A missing reviewer must not stop useful authorized engineering. Resource admissions may block a run, but must not cause a different model/profile to be represented as the requested one.

## 12. Publication and definition of done

Create the following under `docs/semantic-perception/`, adapting filenames only where the repository already has a consistent equivalent:

- `cycle-14-protocol.md`, `cycle-14-architecture-audit.md`, `cycle-14-atom-contract.md`.
- `cycle-14-integrated-reference.json`, effective-profile receipts, model/encoder/data/selection/calibration locks.
- `cycle-14-runtime-parity.json`, per-call latency/progress traces, native correction/replay/restart receipts.
- `cycle-14-error-analysis.json`, per-source component metrics, gate report and failed-attempt census.
- `cycle-14-annotation-guide.md`, schema, manifest, validator/import instructions and annotation-status report.
- `cycle-14-results.md`, `cycle-14-package-matrix.md`, `cycle-14-reproduction.md`, resource/neural ledgers, validation record and artifact manifest.

Keep raw licensed/private text, reviewed labels where redistribution is restricted, weights, feature arrays and journals outside Git. Publish reproducible manifests, permitted small fixtures, hashes and aggregate evidence. Do not publish private reviewer information.

Commit the implementation and selection locks before final access. Validate in a fresh detached checkout: full suite, actual selected main-loop execution, controlled load, native integrity/restart, selected numerical refits, fresh cache-disabled inference and corpus/label hash reconstruction. Reused environment/assets are not an independent installation. Meaningful new tests must cover the identified integration and semantic-contract risks; do not add tests solely to increase the count.

Document any post-freeze reporting or compatibility repair with its own revision and validation. If semantic behavior changes, invalidate the affected frozen results and evaluate a newly locked version; do not attach old metrics to it silently. Preserve earlier reports and failed attempts.

Push the verified research branch to `fork` without force, verify local HEAD, remote Git and GitHub API SHAs agree, and finish with a clean working tree. Do not merge to the default branch or enable experimental defaults.

The completion report must distinguish:

1. Which actual integrated profile executed, and whether component/runtime parity holds.
2. Whether the real loop met deadlines and admitted work completed under the tested load.
3. Which semantic decisions improved, failed or remained unavailable.
4. What independent annotations were actually obtained, and which claims remain blocked.
5. Exact implementation/evaluation/publication revisions, tests, resources, failed attempts and reproduction limits.

**Definition of done:** an explicitly configured, measured native Iter perception path that retains uncertain occurrences, produces and revises contextual propositions through supported evidence, and has an executable route to independent graph-level evaluation. A research gate may legitimately fail; execution completion must not be presented as demonstrated contextual understanding.

## 13. Pinned source references

All references below use the published Cycle 13 revision. Read the corresponding local code before implementation; names here are verified starting points, not permission to invent APIs.

- [Results][c13-results] and [gate estimates][c13-gates].
- [Selection lock][c13-selection], [architecture audit][c13-architecture], [atom contract][c13-contract].
- [Error analysis][c13-errors], [validation][c13-validation], [reproduction][c13-reproduction].
- [Actual main harness][c13-main], [configured worker][atom-worker], [native joint pipeline][joint-pipeline].
- [Refinement tool][refine-tool], [native client/service][atom-service], [context integration][integration].
- [Relation evaluation and oracle behavior][relation-evaluation].

[c13-results]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-results.md
[c13-gates]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-gates.json
[c13-selection]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-selection.json
[c13-architecture]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-architecture-audit.md
[c13-contract]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-atom-contract.md
[c13-errors]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-error-analysis.json
[c13-validation]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-validation.json
[c13-reproduction]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/docs/semantic-perception/cycle-13-reproduction.md
[c13-main]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/experiments/semantic/cycle13_agent.py
[atom-worker]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/perception/atom_worker.py
[joint-pipeline]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/perception/joint_grounding.py
[refine-tool]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/tools/semantic_atoms.py
[atom-service]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/perception/atom_service.py
[integration]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/perception/integration.py
[relation-evaluation]: https://github.com/machieke/iter/blob/b943f1379880fb32105060ecd572a5e41ac2e152/experiments/semantic/cycle13_relations.py
