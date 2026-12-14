# Cycle 14 results — integrated native perception, limited semantic gains

Cycle 14 delivers an explicitly configured perception path through the actual Iter
loop, durable bounded background refinement, matched native component evaluation,
and a complete blinded annotation workflow. The operational reference is retained.
The learned role treatment fails its locked gain/noninferiority gate; the new
relation scorer increases annotation-relative recall but lowers F1. No independent
contextual reviews were obtained.

The 24 locked runtime cells have recorded outcomes: 23 pass and one loaded warm-correction
trial hits the 240-second finite-batch limit after 8 of 10 planned tool calls. All 238
recorded tool calls in those 24 outcomes are below five seconds, but the complete
deadline/finite-main gates do not pass. An original monitor failure also interrupted
an additional attempt, which encountered service unavailability. **The all-attempt
progress gate fails.** Native jobs in the timed-out trial completed, which is narrower
than successful completion of the actual main loop.

## Executed reference and engineering outcomes

The executed profile is
`executed-profile-v14:c472d7f1783de6fbf1812d9bd1b43e59311197842f5d702dd5eb11b6bb189af1`.
It combines high-recall registration 512, contextual greedy mention selection 64,
separate syntax role selection 64 with joint composition, selected bounded lexical
identity 16, global relation candidates 256/fanout 16, the frozen 398-feature predicate
model and pinned BGE Late Chunking. This is a newly reconciled integrated reference;
it does not inherit historical component scores.

Actual configured worker/offline native parity passes for reference, role-only and
relation-only profiles, with 647, 649 and 671 matching semantic atoms respectively.
Historical selector, identity, relation and role summaries separately reproduce
exactly under the original frozen Cycle 13 revision, excluding only wall seconds.
The three profiles each pass 15 authored native scenarios, exact restart/rebuild and
replay, cancellation/stale guards, lost-ack reconciliation and unrelated-source
preservation. Informative PLN premises disappear after authorized support withdrawal.
Readback receipts distinguish classifier proposals from qualified source-supported
interpretations; model scores and similarity do not become independent Support.
See [parity and native receipts](cycle-14-runtime-parity.json) and
[effective profiles](cycle-14-effective-profiles.json).

| Gate | Outcome |
|---|---|
| Strict configuration and worker/reference parity | PASS |
| Native integrity on authored fixtures | PASS |
| Recorded runtime cells | 12 idle PASS; 11 loaded PASS + 1 finite-batch FAIL |
| Original/all-attempt progress / finite main | FAIL: monitor interruption and loaded batch timeout |
| Complete deadline matrix | FAIL for loaded: only 118/120 planned tool calls; recorded calls below 5s |
| Fresh role composition improvement | FAIL |
| Fresh selection/identity and relation confirmation | UNAVAILABLE_FRESH_COHORT |
| Independent selective commitment and graph/query quality | BLOCKED_ANNOTATION |
| Annotation packet/importer/graph-adapter delivery | PASS; reviewed 0 |
| Complete resource-counter coverage | INCOMPLETE; missing counters and monitor failures explicit |

## Actual-loop responsiveness and completion

Each load condition includes six warm and six fresh-process cells, with ordinary,
multi-turn, in-flight correction and restart scenarios in locked randomized order.
CPUs 4–7 serve the trial; controlled load adds two CPU workers. Research tasks use
CPUs 0–3. The ordinary outer tool deadline remains 5s, inner tool work 4s and aggregate
context injection 1.5s. Worker slices are 20s/max 32 operations; the finite batch bound
is 240s, including model/parser startup and warmup. Pending acknowledgements do not
count as useful answers.

| Load | Recorded cells | Tool calls | Tool seconds p50 / p95 / max | Longest batch seconds | First useful after ingress seconds p50 / p95 / max |
|---|---:|---:|---|---:|---|
| idle | 12 | 120 | 0.761 / 1.199 / 1.551 | 165.18 | 31.73 / 43.22 / 47.37 |
| loaded | 12 | 118 | 0.965 / 1.681 / 1.749 | 243.52 | 41.54 / 50.24 / 53.49 |

The first 14 trials completed under the original monitor. Its `du` failure interrupted
`idle-restart-1`; that queue had reached done, but the main process subsequently
reported unavailability/transport errors and did not yield a verified complete
trial. The interrupted trace and shutdown tail remain recorded. Ten trials then ran
under the repaired monitor: one retry and nine previously unstarted cells, all with
the original profiles, order and deadlines. These 24 recorded outcomes have
exact expected native terminal states, supported predicate/source fixture answers and
restart readback. There are no unresolved native jobs, but loaded-correction-1 ends
at the 240-second main deadline (243.52s including shutdown/readback), after only 8/10
tool calls and without a clean main exit. Warmup consumed most of its batch budget;
first useful supported output arrived 218.89s from trial start, 41.28s after main ingress.
The frozen queue-progress predicate passes this native state; the separate strict
finite-main completion gate fails. No retry or deadline extension hides that result.
Two additional fresh-checkout main executions, idle ordinary and loaded correction,
also pass. See [attempt census](cycle-14-runtime-attempts.json),
[every recorded dynamic call](cycle-14-runtime-calls.json), and
[progress/RPC/queue evidence](cycle-14-runtime-progress.json).

The harness invokes actual `iter.metta !(main)` using local scripted model transport.
It tests this finite control flow and authored expected answers; it does not measure
live generative quality, independent task utility or production tail reliability.
Process/parser/cache cold and warm are distinguished; OS cache state is uncontrolled.
The scripted query sequence also affects first-useful latency.

## Fresh role evidence: 54 source groups

The fixed context-10-0 independent scorer was selected on 48 development groups.
There are 54 fresh final groups, short of target 96 but above minimum 30. All 162
source/arm records are complete; 0 retain an execution failure or pending work.
Original 40 triplets and 14 resumed triplets are combined by fixed source index, and
the two overlapping original records match exactly except time/cache accounting.

Values are source-mean percentages; paired changes show percentage points and
multiplicity-adjusted intervals (10,000 source resamples, seed 14, family 8).

| Endpoint | Reference | Learned contextual | Paired change [adjusted interval] |
|---|---:|---:|---|
| Trigger F1 | 67.43 | 67.43 | 0.00 (unchanged) |
| Argument F1 | 45.45 | 52.11 | +6.66 [-0.38, +13.73] |
| Role F1 | 36.10 | 36.80 | +0.70 [-4.75, +6.34] |
| Grouping F1 | 13.54 | 11.02 | -2.52 [-10.68, +3.24] |

Independent and joint assignment are identical. The learned arm predicts 216
argument/role links versus 157 reference links. Correct arguments rise 106→135 and
correct labels 85→98, while exact complete frames fall 17→15 out of 146 gold frames.
ARG0/ARG1 reversal diagnostics rise 10→16. Trigger recall is unchanged; 274 of 275 gold
argument occurrences are registered. Evidence/attachment and complete-frame quality,
not broader registration alone, remain bottlenecks. The argument point gain does
not satisfy the locked role-or-grouping target; adjusted role/grouping noninferiority
also fails. No seed, threshold or solver was retuned after final access.

UP supervises predicate-local heads, not full spans or automatic PropBank senses.
External ARG labels remain frame-specific. Reference readback has 32 unmapped
predictions; the learned label vocabulary has 0, which is not itself proof of better
contextual interpretation. Development source-resampling seeds remain diagnostics.
See [per-source role metrics](cycle-14-role-final.json) and
[error decomposition/intervals](cycle-14-error-analysis.json).

The development serialized-gold oracle retains 124/124 triggers but its frozen adapter
reads 226/234 arguments/labels and 117/124 complete frames. A direct native audit reads
all 234 arguments and 124 frames: the eight missing heads are repeated-role Participants
collapsed to the nearest head when EVENT_FRAME metadata is absent. This is an adapter
projection loss, not lost native data or a learned error. Original denominators and
frozen scores remain unchanged. Other gold substitutions change admission populations
and are separate diagnostics, not matched automatic ceilings.
[Oracle ledger](cycle-14-role-oracles.json), [all-Participants audit](cycle-14-gold-readback-audit.json).

## Relationships and preservation: 36 exposed regression sources

All 500 upstream Re-DocRED test sources were previously exposed, leaving zero fresh
confirmation sources. These 36 prior-final groups are explicitly regression. The
full native reference, role-only and relation-only pipelines preserve selected IDs,
identity choices and ordered candidate pairs exactly. All 108 records are retained;
0 have execution failures or pending work.

| Source-mean endpoint (%) | Reference | Role-only | Relation-only |
|---|---:|---:|---:|
| Mention precision | 38.35 | 38.35 | 38.35 |
| Mention recall | 84.92 | 84.92 | 84.92 |
| Identity macro pair F1 | 34.99 | 34.99 | 34.99 |
| Relation candidate recall | 48.16 | 48.16 | 48.16 |
| Relation macro F1 | 5.87 | 5.87 | 4.42 |

The primary new research arm is relation-only under the preregistered lexicographic
rule; operational selection retains the reference. Both stage primaries worsened
on development, so the combined arm was not admitted. No fresh relation gain is
established. [Full integrated metrics](cycle-14-component-metrics.json).

Cached native proposal diagnostics isolate predicate ranking and annotation-relative
oracles. Development matched top1 accuracy changes 40.26→40.43%; the selected at-most-two
hit rate 52.01% largely reflects a second alternative. Regression top1 changes 42.41→44.20%,
while at-most-two reaches 54.18%. Regression proposals rise 6,858→13,525 triples and
annotated hits 236→328. Reversed annotated triples rise 38→85, and wrong predicates on
annotated ordered pairs 421→955. Missing relation labels are not certified negatives;
all these predictions remain unverified. No calibrated existence/NONE head was fitted.

On regression, pure predicate substitution preserves pair admission/slot counts and
changes reference F1 from 5.81% to 12.19%; annotation-relative acceptance filtering alone
reaches 23.61%, and their joint intervention 53.90%. For the selected scorer the respective
values are 4.39%, 8.13%, 25.47% and 46.92%. Gold endpoints are a separate population
intervention. These oracle scores do not demonstrate genuine relation existence or
calibration. [Relation oracles/seed diagnostics](cycle-14-relation-oracles.json),
[directed/multilabel error counts](cycle-14-native-error-audit.json).

The type audit revisits historical MISC/TIME/NUM suppression without retuning. Counts
below distinguish registration from typed entity eligibility and final attention.

| Gold type | Gold spans | Any exact registered span | Entity-eligible registered | Entity-eligible selected |
|---|---:|---:|---:|---:|
| MISC | 147 | 112 | 109 | 100 |
| TIME | 129 | 112 | 97 | 92 |
| NUM | 58 | 50 | 48 | 42 |

Short UP development sources retain all 16 registered NUM occurrences globally and
in the available role-local view, yet activate none as roles. Attention retention
alone is not successful attachment. Four sources emit no automatic composition view.
[Type suppression details](cycle-14-type-suppression.json).

## Annotation delivery and remaining validity limits

The blinded MultiWOZ 2.2 queue contains 200 standalone messages and 100 multi-turn
sequences, meeting delivery targets with authentic corpus text. Independent reviewed
counts remain 0/200 and 0/100. The private JSONL packet and small CSV export have a
public source/license/hash/split/exposure manifest. Guidelines, Unicode code-point
spans, completeness masks, reviewer independence/disagreement/adjudication fields,
immutable import validation and a prefix-isolated native graph/query adapter are
implemented. Missing graph projections remain explicit losses; later turns cannot
leak into earlier evaluation.

Calibration, selective commitment and independent full-context graph/query utility
remain blocked. The next external dependency is blinded human review, including
independent double review of the held-out quality set. No reviewers were contacted
or labels purchased. [Guide](cycle-14-annotation-guide.md),
[status](cycle-14-annotation-status.json), [manifest](cycle-14-annotation-manifest.json).

## Verification, resources and publication attribution

- Published baseline: `b943f1379880fb32105060ecd572a5e41ac2e152`, 347 tests passed.
- Frozen semantic implementation/evaluation: `99c49f0a036cf2b516ab267a0c027b57882d8ce4`, 377 tests passed in a fresh detached checkout.
- Operational recovery: `8175674` and `3c9ba45`; the latter fresh checkout passes 380 tests. All 395 frozen file hashes still match.
- Reporting source revision: `ab71146d8b8e34e38d3a91c37f3d3e1a116afae1`. The publication revision is the commit containing this completed report; the final local/Git/API receipt is retained privately to avoid self-reference.

Selected 188-feature role and 462-feature relation refits have zero numerical drift.
All six reconstructed corpus/label/manifest hashes match. Fresh cache-disabled
inference, cache reuse, eviction/re-encoding and lazy/reference pooling pass; pooling
drift is 0 and padding maximum absolute drift 7.63e-6 is within the locked 1e-5 tolerance.
These checks reuse pinned local environment/assets and are not an independent installation.
[Validation](cycle-14-validation.json), [reproduction](cycle-14-reproduction.md).

The absolute windows began 07:50:23 UTC and were never reset: neural work closes 11:50:23,
numerical work 15:50:23, with 20 minutes reserved. Registered-job makespan is
1.77 hours; overlapping job wall time sums to
5.06 hours. Peak sampled aggregate RSS is
12.03 GiB, new Cycle 14 artifacts peak at
1.73 GiB, minimum global free disk is
22.88 GiB and the largest retained sampling gap is
2.07s. Paid API/GPU/annotation spend is $0.

There are 10 failed/stopped supervisor attempts,
including pre-freeze harness errors, both original `du` monitor interruptions and
the deliberate first-partition stop. Every attempt is retained. The old monitor
omitted stderr; disappearing temporary files are a supported mechanism, not a proven
cause. CPU samples are absent for earlier completed jobs, and some fault/partial paths
lack encoder counters. The observed neural lower bound is 610
forwards/20,122 tokens; it is not a complete total. Runtime
startup, queue/RPC/operation timings, available CPU counters, cache/forward reuse and
missing coverage are documented. Do not equate $0 paid spend with zero compute cost or
claim uninterrupted complete accounting.
[Resource ledger](cycle-14-resource-ledger.json), [neural ledger](cycle-14-neural-ledger.json),
[all attempts](cycle-14-failed-attempts.json), [artifact manifest](cycle-14-artifact-manifest.json).

Publication targets `fork` only, without force or a default-branch merge. Experimental
defaults and permanent ontology promotion remain off. The result is a measured native
execution path and an executable route to independent review; contextual understanding
and calibrated semantic improvement are not established by this cycle.
