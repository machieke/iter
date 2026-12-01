# Cycle 5 preregistration

Registered 2026-12-01 before Cycle 5 model selection, calibration or final scoring.
Frozen baseline: `84d73bacec7b3dff5584234b49eefdfb165ae321` on
`research/semantic-perception`. Publication is to the configured `fork` remote,
`machieke/iter`. The [execution brief](../../iter-cycle-5-codex-instructions.md)
defines the thirteen work packages. Earlier reports and the invalid Cycle 4
attempt remain intact. All previously inspected evaluation data is now
development/regression evidence, never a fresh confirmatory holdout.

## Questions and gates

Does access to all relevant context improve same-expression sense discrimination?
Does labeled experience improve fixed concept memory under matched supervision?
Can calibrated evidence be revised with useful automatic annotations? Higher
width is secondary to these questions. No threshold relaxation or final-score
selection is permitted. Perception, packet mode, routing and promotion remain
opt-in; this cycle does not authorize deployment or ontology discovery.

Primary endpoint: macro sense accuracy, averaging observations within each
acceptable canonical sense, then senses within expressions with at least two
observed known senses, then expressions. Canonical grouping uses the first sorted
acceptable in-inventory label; correctness accepts any gold sense. Report exact
eligible counts. Ungated known MRR/Recall, gated known accuracy and pairwise
margins are separate endpoints. Ties use deterministic concept IDs, with tie
frequency and fractional tie credit reported as sensitivity analyses.

Use 2,000 paired grouped bootstrap replicates, seed 5: documents and expressions
for WSD, dialogues for progressive tasks. Nominal intervals are 95%. Primary
families use Bonferroni intervals: three native new-versus-old sense comparisons,
six transfer-versus-target-native MRR comparisons, three experiential-versus-
matched-supervision comparisons, and three natural automatic-versus-snapshot
correction comparisons. An absent/ineligible member remains unestablished;
do not reduce the correction family after seeing scores. Other ablations are
exploratory. Small subgroups (<20 observations or <5 independent groups) cannot
pass a research gate. Report both cluster conventions; both lower bounds must
pass when both apply.

Locked targets: structural and useful development context visibility for every
primary view; positive paired sense-accuracy improvement; transfer MRR margin
-.05; positive experiential improvement under equal label access; aliased-unknown
recall >=.70 at precision >=.80; known coverage >=.20 at selective error <=.05
(accepted unknowns are errors); positive natural automatic correction gain;
replay/restart drift <=1e-10; actual PLN withdrawal/re-inference matching rebuild;
no baseline test regressions. Unknown/risk gates require point targets and
conservative nominal 95% interval bounds, reported separately. Empty-alias
performance cannot pass the aliased-unknown gate. Missing natural scope or
coreference labels cannot pass those validation claims.

## Assets and resource ceilings

Reuse pinned local float32 Qwen 0.6B, BGE-M3 and Mixedbread 1024D checkpoints,
Qwen 4B 2560D and frozen BERT/RoBERTa/MPNet 768D controls. Exact revisions and
verified asset hashes are inherited from
[cycle4-models.json](../../experiments/semantic/cycle4-models.json); provider cards
are checked again for used representations. Qwen variants are related families.
Qwen 8B/4096D is conditional on primary visibility and measured throughput;
E5/Jina/Voyage are conditional additional cells, not substitutes for primary
independent models. No unreviewed remote code, quantization or implicit downloads.

Observed host: Xeon W-2225, four physical/eight logical CPU cores, 78 GiB RAM,
about 61 GiB available and 123 GiB free disk; no usable GPU. Ceiling: 48 GiB
aggregate experiment RSS, 60 GiB additional Cycle 5 artifacts, retaining at least
25 GiB free disk. Reuse earlier assets by references, not copies. Primary encoder
tier: six elapsed hours from its first visibility forward pass, including all
primary readout/marked-target work and retries. High-width tier: two elapsed
hours from its first forward pass, only after primary visibility decisions.
Record absolute deadlines before starting each tier. No reset on restart.
Forecast from measured batches; prioritize eligible views, full-width paired
data and final inputs. Preserve checksum-verified partial shards and explicitly
block unavailable exact sizes/seeds. CPU fitting, engineering tests and scoring
can continue after inference stops. No API transmission, paid calls, GPU
provisioning or services. Report $0 API spend and unmetered local CPU cost.

## Data and sealing

Alignment training remains the corrected Cycle 4 SemCor training split and its
nested 1k/5k/10k/25k/50k document-grouped samples, seeds 0/1/2. Keep the frozen
6,578-entry WordNet 3.0 inventory and withholding policy for the primary WSD
comparison. This keeps candidate identities and label access fixed while query
and prototype representations change. Previously inspected WSD/WiC datasets
may support development and regression, but are never relabeled fresh.

Fresh source: the publisher's MASC sentence archive (53 word/POS sets in the
downloaded five-round release, not the later advertised 114-word corpus).
Pin archive hash before construction. Parse exact standoff regions, original
document paths and annotator labels. Map WordNet 3.1 sense keys to the frozen
3.0 dictionary only by exact lemma key; report mapping failures and version
limitations. Never reinterpret an unmappable label as semantic unknown.
Keep the union of mapped annotator labels; preserve disagreement and original
special labels separately. All-unresolved annotations form an abstention
diagnostic, distinct from withheld known senses. Report annotator agreement for
available multiply annotated WSD, not as dialogue annotation agreement.

Normalize original corpus paths and group by original document and source
collection (parent path), with deterministic hash split modulo 10: 0–1 development,
2–3 calibration, 4–9 final. Source collection means this explicit directory-level
group, not guaranteed author/domain independence. Select up to 2,400 development,
2,400 calibration and 5,000 final mentions by stable ID hash, without balancing
on gold labels. Report the resulting natural prevalence and a separate equal-
stratum metric. Target 200 ambiguous expressions, 200 multiword mentions and
500 aliased unknowns; shortfalls remain visible. Add no unseen final expressions
to the frozen inventory. Supplementary new sources require a dated amendment
before their scores are inspected.

Remove exact normalized-context and five-shingle Jaccard >=.8 overlap across
splits and with prior training/evaluation/definition contexts. Group all duplicate
occurrences before splitting; keep whole source documents together. Observation
IDs combine source, original document, source offsets and target offsets. Assert
unique IDs, context consistency, exact label-key coverage and no cross-split
document/source-group collisions before scoring. Preparation may read labels to
package manifests and aggregate coverage; final labels live in separate sealed
files. Selection/calibration code must operate with final labels absent or malformed.

Natural dialogue source: MultiWOZ 2.2 at upstream commit
`fe0c8e65cfcd8462bd33c86e35f21addc84ca82b`, repository MIT terms. Keep official
train/dev/test dialogue splits; partition official train for fitting/calibration
by dialogue ID hash. Aim for 200 final dialogues and 100 slot-value correction
events. A correction is a changed nonempty acceptable slot-value set, not every
annotation revision in the dataset's history. Use all user turns in selected
dialogues and keep system claims as attributed context. Dataset character spans
and copy-from annotations are gold; inferred categorical spans, retraction links,
scope and cue labels must be marked derived. Schema slots/values define fixed
task concepts, not WordNet senses. These are human-written task-oriented dialogues,
not an unrestricted natural-conversation benchmark. No second human annotator is
available in this execution; report that gap rather than invent agreement.

## Context eligibility and selection

Architecture-aware space contracts include exact model/tokenizer revision,
layer, pooling, attention direction, normalization, prompt/carrier, dimension,
token budget and the character-offset convention. Actual occurrence offsets
belong to cache identity/provenance, so each occurrence does not become an
incompatible semantic space. Opaque access is unknown until documented/tested.

Use authored development pairs covering at least 20 polysemous expressions:
matched-position prefix/suffix evidence, neutral/irrelevant clues, negation,
competition, correction, position swaps, multiword spans, repeated occurrences,
padding and over-budget inputs. Keep suffix-invisible causal pooling as a negative
control; never alter pretrained attention. Report relative vector change, cosine
distance, gold/alternative margin changes, accuracy and irrelevant sensitivity.
Eligibility requires structural access, suffix paired accuracy >=.60, accuracy
gain over neutral >=.10 and mean relevant margin gain > mean absolute irrelevant
margin change. Target-switching accuracy must exceed .50 across controlled
same-context pairs. These are development screening rules, not final success.

Candidate views: frozen native span, final-token readout, supported EOS readout,
target repeated after context, marked-context documented output and target-free
documented output. Use ordinary existing tokens; JSON-escape context and exact
occurrence fields. Provider query instructions are explicit; document instructions
follow the provider contract. Never silently truncate; over-budget contexts fail
with an accounted exclusion. Test Unicode, multiple occurrences and injected
delimiter-like content as data. Target-conditioned carriers may require a forward
pass per distinct occurrence, even when requests are batched.

Among eligible views choose one per primary model using mean alias-gated macro
sense accuracy on development against definitions and training prototypes,
equally weighted. Ties: fewer required forward passes, then fixed view order
above. Compare selection at 5k and 25k where inputs complete; use the larger
completed preregistered size, label bounded selections. Commit eligibility and
selection locks before final scoring. Ineligible views remain diagnostics;
if a model has no eligible view its primary gate is blocked, not waived.

## Prototypes, maps and calibration

Inventory alternatives: definitions, one labeled exemplar, centroid, up to 5/10/25
exemplars, up to three deterministic training clusters, and .5 definition/.5
experience score hybrid. Select exemplars by stable training ID; report senses
with insufficient support. Definition-only uses no training labels. Compare
experience to lexical-prior and ridge sense-classifier controls on exactly the
same labeled examples, plus definition vectors with the same prior information.
Do not call an advantage over unsupervised definitions matched supervision.
Keep candidate identities/retrieval rules fixed, score multi-prototype concepts
by maximum cosine, and report cost/hubness/dispersion/support/source diversity.
Prototype versions retain provenance, conflicting evidence and explicit withdrawal;
unknown observations cannot create concepts automatically.

Fit the primary six-direction native 1024D grid at all five sizes/three seeds
(90 planned maps) only after eligible selection. At 50k seed 0 compare uncentered,
proper, positive affine scale, ridge, random and shuffled controls. Identity is
an exact compatible-space baseline, not a map between incompatible space IDs.
Float64 fit and inference are the reference; reduced precision must pass scores,
rankings, posterior and decision checks, not just vector tolerance. Selected
16/128/512/768 training-only PCA controls are representative, not a repeated full
Cartesian sweep. Preserve 768D controls as regression where no fresh compatible
input extraction completes. Source-only transfer records zero target-query passes.

Factorial asymmetry tests hold queries, candidates and pairs fixed: old/new source
view × old/new target definition view, then definition/experience inventories.
Refit each space pair. Diagnose ties, normalization and conditioning separately.
Residual/displacement maps are exploratory, only on context-complete eligible
views with matched neutral carriers. Transport differences with the linear part
only. Direct/independent two-hop/canonical paths use complete affine composition;
routing remains off. High-width 5k/10k/25k/50k cells and both rectangular directions
remain separately identified. MRL uses documented trained final outputs only.

Fit probability temperatures and open-set logistic features on calibration:
maximum, margin, entropy, candidate count, neighborhood similarity and prototype
dispersion when available. Choose thresholds on development, grids 0:.01:1,
maximizing recall subject to precision .80 and known coverage subject to error
.05. An infeasible constraint abstains. Compare lexical availability, fixed .8,
score/margin thresholds and residual compatibility separately. Report natural
prevalence, fixed strata, empty-alias and aliased-unknown metrics, set-valued
NLL `-log(sum(p_gold))`, Brier convention, ECE and risk/coverage. No unvalidated
prior-shift correction. Commit threshold/method/artifact identities before scoring.

## Incremental execution and publication

Compare snapshot, gold packets, automatic packets and hybrid fallback under
matched inputs/encoder budgets. Measure automatic extraction/reference/retraction
separately from downstream accuracy. Correlated observations form conservative
groups; corrections retire evidence and invalidate dependent conclusions. Replay,
out-of-order arrivals, candidate changes, conflicting speakers and restart receive
explicit fixtures. Natural unavailable scope annotations are a data limitation.

Replace full-history transaction copies where possible with indexed span/evidence
and reverse-dependency structures and affected-state transactions. Compare against
the frozen full-recomputation oracle on randomized mutation/restart sequences.
Benchmark 64/256/1024/4096/16384 packets, including fanout, serialization and
checkpoint cost; no O(1) claim for growing persistence or dependency fanout.
Use existing channel/worker and verified local PeTTa, attributed typed assertions,
separate calibration of truth conversion and explicit rebuild oracle. No hosted
LLM invocation or privileged instruction promotion from experimental output.

Publish all planned cells with completed/failed/blocked/deferred/unauthorized
status, negative outcomes, all gate families, data and representation audits,
fit/prototype/calibration identities, runtime/PLN evidence, resources, figures,
reproduction commands and fresh-checkout validation. Large assets and raw data
stay ignored. Commit coherent packages, push without force to the fork and verify
local HEAD, Git remote and GitHub API SHA equality and a clean working tree.

## Source-integrity clarification, 2026-12-01 21:43 UTC

MASC preparation encounters original source spans that resolve to different text
in different word/POS exports, and 52 sentence records without original offsets.
Quarantine all versions of conflicting contexts/observations and exclude records
without source offsets before sampling. Publish the text-free ID census. No
arbitrary label winner, invented coordinates or scoring of ambiguous identities
is allowed. This is a preparation audit before any Cycle 5 final scoring; no
selection threshold or research gate changes.

Also reject target regions whose surface is neither the declared word nor one
of its WordNet morphological forms. This catches exported regions pointing at
another word; ordinary plurals that are also independent lemmas are retained
through the full morphological candidate set. This uses input annotations, not
model performance. Record the exclusion count before freezing corpus identities.

## Selection compute clarification, 2026-12-01 21:48 UTC

The first controlled readout batches take about 250–290 seconds for 300 query/
definition inputs per model under concurrent CPU load. Natural development
selection therefore uses the first 600 development observation IDs by the
declared stable hash, equally for every candidate view. Encode only inventory
aliases for those queries and training examples belonging to those candidates
from the fixed 5k (and conditional 25k) training pool. This preserves the gated
selection endpoint and label budget without encoding unused inventory entries
or unrelated training examples for each candidate. Full final scoring retains
the complete fixed inventory and all 5,000 final queries. This reduction is
declared before any natural-development representation scores are computed.

## Development search extension, 2026-12-01 21:55 UTC

All six initial BGE views fail the unchanged target-switching eligibility check.
Before natural-development selection, extend only BGE's native span search to
layers 6/12/18/24 with mean/first/last pooling, extracted in a shared full forward
pass. Apply the same structural and numerical eligibility thresholds. Preserve
the original failed views. This is an adaptive development search motivated by
a controlled failure, not an untouched confirmatory candidate set. The natural
development selection budget and final gates remain unchanged.

## High-width resource ordering, 2026-12-01 22:13 UTC

Start the fixed two-hour tier after the three primary visibility decisions.
Prioritize 2560D final-token and marked-context modes, which qualified on the
smaller related Qwen checkpoint, but require independent eligibility here.
The original causal span is structurally ineligible. Other high-width views and
4096D extraction depend on measured throughput and the unchanged aggregate
resource ceiling; incomplete 5k/10k/25k/50k cells remain blocked.

## CPU scheduling clarification, 2026-12-01 22:43 UTC

After a real Qwen final-token fixture check gives zero maximum absolute difference
between one and three CPU threads, permit 1–3 intra-op threads for that unchanged
FP32 representation as other inference processes finish. Record thread count in
new extraction shards. This changes CPU scheduling, not carriers, dimensions,
precision, labels, thresholds or either absolute tier deadline.

## Primary-cell scheduling, 2026-12-01 23:30 UTC

Before opening WSD final labels, prioritize the locked seed-0 50k transfer
comparison after completing the three-seed 1k/5k pools needed for prototype
selection. Complete seed-0 10k/25k/50k in that order, then resume the remaining
three-seed 10k/25k/50k unions. Nested observation identities, methods, thresholds,
multiplicity families and both absolute deadlines remain unchanged. Other
seeds retain their planned cells and cannot inherit seed-0 results. This is a
compute-order amendment motivated by measured CPU throughput, not final scores.

At 23:56 UTC, correct the scheduling prerequisite: prototype selection requires
the exact **seed-0** 5k pool, not completion of all three seeds. Complete seed-0
1k/5k/10k/25k/50k first, then the three-seed unions at all five sizes. This removes
an unnecessary wait before the prototype lock and prioritizes the registered
50k seed-0 gate under measured throughput. No WSD final labels have been opened;
all sample identities, comparisons, other planned cells and deadlines are intact.
