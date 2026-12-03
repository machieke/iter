# Cycle 9: actual contextual atoms, cheaper encoding, unresolved semantic quality

Cycle 9 implements a bounded, opt-in natural-language-to-**actual PeTTa AtomSpace**
loop. The existing Iter channel and tool functions receive a message, the worker
constructs contextual atoms, actual pattern matching and PLN query them, and a
later correction withdraws only affected support. The final fresh checkout passed
**245 tests**, compared with the reproduced **224-test baseline**.

**No full semantic research gate passed.** Independent contextual graph, scope,
question-answer and correction annotations are unavailable: the proposed targets
remain **0/200 independently reviewed messages and 0/100 sequences**. Existing
human Re-DocRED entity/relation annotations support narrower diagnostics. Those
diagnostics expose weak automatic coreference and unsupported Wikidata relation
outputs. Defaults and permanent ontology promotion remain off.

The committed [protocol](cycle-9-protocol.md), [architecture audit](cycle-9-architecture-audit.md),
[atom contract](cycle-9-atom-contract.md), [data lock](cycle-9-data-lock.json),
[encoder lock](cycle-9-encoder-lock.json), [selection](cycle-9-selection.json),
[calibration lock](cycle-9-calibration-lock.json) and
[reproduction guide](cycle-9-reproduction.md) distinguish implementation evidence
from semantic quality claims. Earlier cycle reports and negative results remain intact.

## What runs in the actual agent

The semantic authority is one persistent native PeTTa process, named space
`&iter-perception`, shared by the worker and agent tools through a local Unix
socket. SQLite holds ingress and scheduling leases. The journal recovers native
state; it is not a parallel semantic graph. This is separate from the main
agent process's `&self`, and is accessed through actual Iter tool invocation.
The receipt invokes `utils.metta`'s **receive_channel** and **invoke_tool**; it
does not execute the external LLM/main loop.

The [actual agent receipt](cycle-9-agent-receipt.json) verifies the original
channel text, the existing channel wrapper prefix, queue capture, resumed worker
stages **1 → 3 → 4**, and tool results from the same native store. Worker execution
for those three invocations took **2.123 seconds** in the final fresh receipt.
That single-message channel fixture uses the capture hook's explicit
`fixture:unspecified` source ID; correction fixtures provide stable author IDs.
Multi-sender source-identity reliability is not established by those fixtures.
Actual PLN derives a scoped inspection suggestion through two informative rules,
with strength **0.65712**, confidence **0.648**, and separate rule/observation
stamps. These truth values come from explicitly authored diagnostic constants,
not calibrated posteriors.

The [seven authored scenarios](cycle-9-scenarios.json) publish source text,
exact spans, typed deltas, actual inserted/withdrawn atoms, active claims,
before/after native query answers, provenance and budgets. They demonstrate:

- A Jaguar occurrence has competing vehicle/animal/UNKNOWN interpretations. The
  ownership, overheating and garage-visit claims share its discourse referent.
- `Actually, it belonged to my brother` changes the owner returned by an actual
  three-relation native join. The overheating/garage events and their history
  remain intact. Conditional or ambiguous corrections do not erase ownership.
- The animal jaguar in another discourse stays distinct. Novel terms receive
  scoped provisional concepts, never permanent promotion.
- Negated belief, modal/question scope and reported speech remain explicit.
  Alice's reported leak and Bob's disagreement have separate attribution;
  neither leaks into unconditional world facts.
- Exact replay creates no duplicates. Cancellation/resumption and restart retain
  valid completed stages. Evidence withdrawal invalidates dependent PLN results.
  Executable-looking source text remains data.

Native snapshot validation precedes durable intent admission; native transactions
apply deltas atomically. Concurrent distinct deltas, exact concurrent replay,
rollback, crash after fsync, identity conflict, corrupt journal, bounded-query
failure and source-text rejection are checked. Recovery of a physically torn
journal tail is fail-closed rather than automatic repair. Cancellation is
cooperative, not a hard real-time guarantee.

## Independent component results

The fresh, source-disjoint cohort contains **64 train / 16 calibration / 16
development / 64 final documents**. Source/title, normalized full-context and
near-context checks exclude all earlier exposed Re-DocRED documents. Final labels
were sealed until implementation and selection commits. No new posterior was
fitted: the available labels do not calibrate lexical ambiguity, scope or evidence
reliability. The frozen pretrained spaCy parser/NER supplies input-derived proposals.

C was selected on development exact entity-span macro F1 among A–D, with the
prespecified tie rule. All **448 automatic** and **256 oracle** final native graph
cells completed without failed inputs. The final denominators are **1,643 unique
annotated mention spans, 784 coreference pairs and 2,191 directed relations**.

| Arm | Representation / backend | Span macro F1 | Coreference macro F1 | Wikidata relation macro F1 |
|---|---|---:|---:|---:|
| A | Whole message | 0.0000 | 0.0000 | 0.0000 |
| B | Fixed windows | 0.0019 | 0.0000 | 0.0000 |
| C | Syntactic spans, isolated encoding control | 0.3095 | 0.0017 | 0.0000 |
| D | Same spans, contextual pooling | 0.3095 | 0.0017 | 0.0000 |
| E | Hierarchical contextual spans | 0.3132 | 0.0017 | 0.0000 |
| F | E plus bounded atom feedback | 0.3066 | 0.0017 | 0.0000 |
| G | F plus anytime stages / actual PLN | 0.3066 | 0.0017 | 0.0000 |
| Gold spans | Replace entity proposal pool | 1.0000 | 0.0069 | 0.0000 |
| Gold referents | Replace covered reference edges | 0.3132 | 0.2895 | 0.0000 |
| Gold relations | Keep automatic endpoint coverage | 0.3132 | 0.0017 | 0.6745 |
| Gold atoms | Complete human component annotations | 1.0000 | 0.9688 | 1.0000 |

All arms share the actual insertion/query backend. The conservative parser does
not use vector scores to select relationships; the neural cells separately
measure the locked representations. Native vector retrieval can propose type
candidates, with explicit provenance and uncalibrated scores. It cannot merge
referents or supply new independent PLN evidence.

E improves this **span-only** endpoint over C by **0.3727 percentage points**;
the adjusted source-cluster interval is **[0.2491, 0.5124] points**. F/G reduce it
by **0.2892 points**, interval **[−0.5601, −0.0248]**. These use 2,000 paired
source-cluster bootstrap replicates, seed 7, Bonferroni family 7. A small span
improvement cannot satisfy the five-point full typed-graph gate. Feedback adds
some coverage but overgenerates spans in this cohort.

Automatic C finds 1,229/1,643 exact mentions while proposing 6,252 spans; E retains
the same exact coverage with 6,170 proposals. E recovers only **3/784** annotated
coreference pairs while proposing 2,523 pairs. The parser's English predicate
schema has **no automatic Wikidata mapping**: the zero relation scores include all
missed outputs, rather than granting oracle endpoints to automatic arms. The
gold-relation substitution recovers 1,182/2,191 relations at available automatic
endpoints. Complete gold atoms recover all 784 coreference pairs; their macro
score is below one because the locked metric gives zero to two documents with
no positive coreference pairs.

The actual native engine answers **895/895 generated two-link gold-atom path
queries**. These questions are generated from existing human relation labels;
they are not independently reviewed downstream QA and do not establish automatic
PLN utility. The learned relational-compatibility utility comparison remains
unavailable. The single-document component cohort also cannot establish
cross-turn feedback or correction quality.

![Component span quality](cycle-9-component-quality.png)

[Per-document counts and intervals](cycle-9-component-results.json) retain the
failed/missed-output denominators, overlap, endpoint coverage, unknown referents,
nesting and native atom counts. No cross-cycle population comparison is used.

## Late Chunking and representation checks

The eligible encoder is **BGE-M3, pinned revision 5617a9f…, all 24 layers, 1024D,
FP32 CPU**, with FP64 prefix sums/scoring and post-pooling L2 normalization.
Mean, parser-head and fixed center-attention controls are separate typed views.
Special/padding tokens are excluded. Explicit 512-token windows overlap by 64;
long-input and discontinuous-component controls report coverage and cross-window
pooling. The attention control is fixed weighting, not learned model attention.

The first 16 final documents in frozen order contain **1,531 matched syntactic
spans**. All fit one declared context window each:

| Matched treatment | Actual forwards | Encoded sequences | Tokens | Warm CPU seconds |
|---|---:|---:|---:|---:|
| C isolated, batch 1 | 1,531 | 1,531 | 6,572 | 151.462 |
| C isolated, batch 8 | 192 | 1,531 | 6,572 | 50.311 |
| D contextual, all spans/window | 16 | 16 | 4,269 | 12.206 |

This reduces forward calls by **95.69×** against batch 1 and **12×** against batch
8; observed warm latency ratios are **12.41×** and **4.12×**. Model load was
**9.088 seconds**, recorded separately. Jobs sometimes overlapped with validation
on the shared CPU and used fixed arm order; these timings are not isolated
production throughput estimates. F/G explicitly reuse E's exact immutable views,
with zero additional query forwards and E's standalone cost disclosed. The full
final neural job made **2,162 forwards / 3,501 encoded sequences / 38,165 tokens**,
including controls and supplementary boundary proposals.

Suffix and prefix changes altered the Jaguar vector (cosines **0.94724** and
**0.95627**); switching targets within one forward gave cosine **0.90779**.
Left/right padding hidden-state maximum absolute difference was **6.79e−6**,
below the declared 1e−5 FP32 control tolerance. The FP64 full-width orthogonal
Gram error was **1.33e−15**. Fresh cache-disabled inference reproduced the control
arrays exactly, and **all 262 native atoms**, including vector identities and
uncalibrated scores, matched in a fresh reconstruction.

Secondary sentence boundaries had exact span macro F1 **0.0000**; fixed embedding
jump boundaries **0.0103** on the 16-document neural subset. The latter uses
threshold .5, at most 12 words per span and the first 96 words, without label
tuning. This subset is below the preregistered minimum for interval claims.
Discontinuous storage/offset controls passed; independent discontinuous semantic
annotation is unavailable.

Existing Cycle 8 frozen maps use **BGE layer 12, first-target carriers**; these
new layer-24 contextual pooling/window contracts do not match. Cross-model
transfer/reuse quality is therefore **BLOCKED_CONTRACT**, with no fabricated
transfer score or new 8B grid. Previous high-width/BF16 padding failures remain
failed at their original thresholds. [Neural receipts](cycle-9-neural-results.json)
record the exact controls, forwards, pooling work and limitations.

![Late Chunking cost](cycle-9-late-chunking-cost.png)

## Revision, feedback and anytime costs

On eight authored repetitions with matched parser observations, median
incremental correction took **0.06268 seconds**, compared with **0.15780 seconds**
for recomputing both messages. Runtime startup and neural encoding are excluded
from both measurements. Actual retained/rebuilt graphs agree exactly; stored
score drift is zero. There are no calibrated posteriors to test for posterior
drift. Dependency traversal and atom churn are measured and bounded; no constant
time claim is made.

Empty, frozen, relevant, irrelevant and misleading prior controls all retain
uncertainty and perform zero permanent promotions. Relevant cues can raise the
vehicle score; misleading cues can raise the wrong alternative. This is an
uncalibrated candidate mechanism, not proven disambiguation quality. Native view
reuse checks contract, bytes, prior active provenance and context; derived/vector
proposals cannot become fresh independent support.

In a 12-message authored task with three **supplied** priorities, the priority
policy reached all three target paths after **18** stage operations, FIFO after
**53**, and fixed-stage-2 after **33**. Both complete policies finished all 12
messages in 60 operations; fixed-stage-2 used 36 and produced no stage-4 PLN
results. Fair dispatch preserved conversation order and prevented starvation in
this finite fixture. These curves are engineering demonstrations, not passed
independent anytime-quality gates. [Detailed measurements](cycle-9-incremental-results.json)
include times, stages, graph counts and task/PLN coverage.

![Authored anytime cost](cycle-9-anytime-cost.png)

## Gates, failures and reproducibility

Actual insertion/readback, agent access, exact replay, scoped safety, selective
correction, restart/resume/cancellation and retained/rebuilt state checks passed
on the engineering fixtures. Zero observed fixture errors is not a zero
population-error claim: even a descriptive Wilson 95% upper bound for 0/7 would
be about **35.4%**, and these authored cases are not random independent samples.
All six full semantic research gates remain **BLOCKED_ANNOTATION**. Calibration
and automatic grounding remain unavailable; permanent ontology promotion is off.

The final fresh suite passed **245 tests in 95.72 seconds**. Fresh packaging
reproduced all three locked corpus/label/manifest hashes. Native concurrency and
cache-disabled neural replay passed. Existing environments and model assets were
reused, explicitly recorded in the [validation/package matrix](cycle-9-validation.json).
No paid API/GPU, private-data transmission, service deployment or master merge
was performed.

Three unexpected failed jobs are preserved in the [failure census](cycle-9-failure-census.json):
a development native-query construction bug fixed before the final locks; a
missing output directory in the first corpus reconstruction invocation; and the
fresh agent's Python 3.8 syntax incompatibility. The latter was fixed through an
explicit [compatibility amendment](cycle-9-compatibility-amendment.json), replacing
formatting-only context-manager syntax. Original selection locks remain intact;
no semantic algorithm or evaluation threshold changed after final release.
The final actual agent receipt and complete suite passed after that repair.

[Resource receipts](cycle-9-resources.json), [artifact hashes](cycle-9-artifacts.json),
[work-package status](cycle-9-package-matrix.md) and executable reproduction
commands preserve actual runtime evidence, authored fixtures, independent
component diagnostics and blocked work separately. The next research priority is
independently reviewed contextual evidence/coreference and calibrated type and
relation interpretation over this real substrate, followed by contract-matched
cross-model quality checks. More ontology-discovery features are not justified by
these results.

All **1,528 resource samples** were healthy. Peak aggregate registered RSS was
**3.855 GiB**, sampled new Cycle 9 artifacts **453.85 MiB**, minimum free disk
**49.433 GiB**, and maximum sampling gap **1.138 seconds**. The unchanged admission
limits were 16 GiB RSS, 8 GiB new artifacts, at least 30 GiB free disk and five-second
sampling gaps, with four/eight-hour neural/numerical windows. There were **29
completed and three failed supervised jobs**; failures and retries remain in the
receipts. Existing environments, weights and checkout copies are excluded from
new-artifact accounting, and metadata export is explicitly outside research-job
counts. All substantive execution finished within the original deadlines.
