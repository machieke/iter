# Cycle 9 preregistered protocol

## Scope and priorities

Build an opt-in natural-language-to-actual-PeTTa-AtomSpace loop, then measure it.
The frozen baseline is `c2967b19936703990921ece8641523efa64b96fa`. Earlier research
and negative results remain intact. Priority is actual safe insertion/readback,
agent channel/tool access, contextual queries, correction and restart. Permanent
ontology promotion and experimental defaults remain disabled.

The [architecture audit](cycle-9-architecture-audit.md) records actual APIs.
The [resource admission](cycle-9-resource-plan.json) locks an eight-hour overall
window and four-hour neural window from 2026-12-03 16:57:51 UTC, 16 GiB registered
RSS, 8 GiB new artifacts, at least 30 GiB free disk and five-second sample gap.
All tests, runtime experiments and inference use the existing resource supervisor
with the separate Cycle 9 root. Model inference uses two CPU threads. The last
ten neural minutes are reserved for verification. No paid API/GPU, new 8B grid,
private-data transmission or deployment is admitted. Previously acquired model
weights and environments are reused and excluded from new-artifact accounting.

## Locked design

Semantic identity is independent of model coordinates. Separate message,
occurrence, concept, referent, event, predicate signature, proposition, scoped
assertion, support and hypothesis atoms. Occurrence IDs bind message identity
and exact component offsets. Stable concept IDs and discourse referents are not
merged by vector similarity. Unknown concepts may receive scoped provisional
IDs; permanent promotion is disabled. Negation, modality, attribution, quotation
and temporal qualifiers are explicit. Unknown scope never becomes affirmative.
Current-state queries require active support; historical assertions remain
queryable after withdrawal. The runtime owns this state.

Stages: 0 message and cheap occurrences; 1 provisional identity hypotheses;
2 contextual event/argument expressions; 3 bounded contextual retrieval and
feedback; 4 actual pattern/PLN reasoning and revision. Every committed stage must
be queryable. Deadlines, stage limits, cancellation and durable progress survive
resume. The scheduler compares priority, FIFO and fixed-stage controls without
claiming hard real-time cancellation. Native transactions and a recoverable
journal provide atomic deltas; exact replay must not duplicate atoms.

Input-derived span proposals include overlapping words/phrases, syntactic
entities, predicate heads/arguments, event and proposition spans. Discontinuous
mentions use explicit component intervals. Compare whole message (A), fixed
windows (B), syntactic isolated encoding (C), the same spans with contextual
pooling (D), hierarchical spans (E), E with bounded AtomSpace feedback (F), and F
with anytime refinement and actual PLN (G). All use the same insertion/query
backend. Whole-message representations that cannot express required occurrences
are recorded as such, rather than receiving invented span credit.

For eligible bidirectional token states, contiguous mean pooling uses prefix
sums, with head and fixed attention-weighted controls. Special/padding tokens
are excluded. Long contexts use overlapping token windows and explicit coverage
metadata. Isolated-span, message and contextual pooling use the same pinned
model, layer, spans and precision. Count logical encoded sequences, actual
forward calls, tokens, pooling work, latency and RSS separately. No causal
target readout is called Late Chunking. Pin the exact locally available
bidirectional model and tokenizer before any new forward. Optional frozen
alignment is a small diagnostic only if representation contracts match.

## Populations and exposure

The seven required scenarios and additional Unicode, adversarial, concurrency,
failure/restart and scope fixtures are authored engineering tests. They are
exposed development material, not independent semantic gold. Publish their
source text, exact spans, deltas and actual query traces.

Seek existing human-annotated resources for component diagnostics. Re-DocRED
is eligible only for its human entity clusters and relations; it does not supply
complete lexical identity, scope, correction or independent downstream-question
gold. Exclude every document/context exposed in Cycle 8 before choosing a new
cohort. Use deterministic SHA-256 ordering with namespace `cycle9-component`:
at most 64 training, 16 calibration, 16 development and 64 final documents.
Freeze exact source revisions, IDs, context hashes, exclusions and held-back
label hashes in a committed data lock. Any text/length/cap exclusions are fixed
before final labels. Final annotations remain mode 000 until implementation and
selection locks are committed. Raw licensed text stays outside Git.

Target 200 independently reviewed messages and 100 multi-turn sequences with
full contextual graph/scope labels. No new human annotation service is authorized
or available in this session. Missing independent review or missing required
fields blocks the affected full semantic research gates. Component projections
of human labels and automatically generated queries are explicitly narrower
diagnostics, never substituted for independently reviewed contextual graphs.

## Measurements and gates

Score spans by exact/overlap match and typed graph edges modulo permissible
instance-ID renaming, preserving direction, roles, context and identity. Use
sets so duplicate atoms earn no recall. Count failed inputs, missed spans and
candidate-pair omissions in end-to-end denominators. Report each output type,
coverage, false merge/reuse, duplicate creation, unknown/unresolved indicators,
query accuracy, correction, stage quality/cost, atom churn, affected dependencies
and actual worker/persistence overhead. Aliases, native views and frozen
source-only transfers are distinct controls; extra target query forwards must
be counted. Scores remain explicitly uncalibrated unless separately fitted.

Mandatory engineering gates: actual insertion/readback and channel access;
zero exact-replay duplicates; zero unintended unconditional facts; zero unrelated
atom loss on correction; retained/rebuilt state equality and posterior drift
at most 1e-10; clean restart/cancel/resume and original channel return preserved.
All must pass before any default change is considered; no default change is
part of this cycle.

Full semantic gates: E graph F1 and G contextual query accuracy each improve
at least .05 over the strongest development-selected simple A–D baseline, with
paired adjusted lower bound >0; D uses fewer forwards than matched C and graph
F1 lower bound >=−.02; F feedback identity/relationship quality lower bound >0;
incremental correction lower bound >=−.02 versus matched recomputation with
lower measured update cost; anytime quality improves at matched cost or saves
at least 25% with quality lower bound >=−.02. Missing required independent gold
means BLOCKED_ANNOTATION. Insufficient groups means INCONCLUSIVE. No gate margin
is relaxed after final labels.

Use 2,000 paired source/dialogue bootstrap replicates, seed 7, Bonferroni family
6 for primary semantic contrasts and family 7 for component arm contrasts.
Require at least 20 observations and five independent groups for intervals;
report conservative Wilson bounds for rare-error proportions. Authored safety
fixtures assert exact zero errors but do not imply zero population error.
FP64 is the scoring reference; preserve full orthogonal invariance checks and
the existing numerical tolerances. PLN strength/confidence remains separate
from any candidate posterior, with provenance preventing repeated snapshots
from becoming independent support.

## Publication

Commit protocol before experiments, then implementation/data/selection locks
before final evaluation. Preserve failed attempts and partial outputs with unique
retry identities. Run the entire regression suite from a fresh checkout plus
actual runtime/channel/PLN and cache-disabled inference checks. Publish exact
cell accounting, omissions, resource scope, traces, failure census, package
matrix, results, reproduction and artifact hashes. Push only to verified
`fork/research/semantic-perception`, without force; verify local/Git/API SHA
agreement and a clean tree. No master merge or experimental default activation.
