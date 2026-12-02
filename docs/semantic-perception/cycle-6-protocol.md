# Cycle 6 preregistration

Registered 2026-12-02 before new-model inference, development selection or final
scoring. Baseline: `28fe0ddfb2cce6b263ccdfc20a3811ecd14719dd` on
`research/semantic-perception`; publication remote `fork` is `machieke/iter`.
The [execution brief](../../iter-cycle-6-codex-instructions.md) defines the scope.
All Cycle 1–5 evaluation data are now development/regression only. Earlier
reports and unsuccessful attempts remain immutable. No deployment, paid APIs,
private-data transmission, autonomous grounding or ontology expansion is authorized.

## Questions, endpoints and gates

Primary question: does candidate-conditioned compatibility improve discrimination
and selective grounding over the best matched baseline? Retrieval geometry,
discrimination, calibrated commitments and reasoning utility are separate claims.
Natural dialogue and authored interventions are separate populations.

Primary WSD endpoint: mean correctness within canonical known senses, then within
expressions with at least two observed known senses, then across expressions.
Correctness accepts any gold sense; the first sorted acceptable known sense is
used only for grouping. Report the observation, sense, expression and source-group
denominators. Also report micro accuracy, MRR, Recall@K, subgroup counts and ties.
Unavailable encodings or missing retrieved gold candidates are errors in the
intended full-population arm, with a separate successful-execution diagnostic.

Use 2,000 paired clustered bootstrap replicates, seed 6. WSD uses both quotation
source and expression clusters; dialogue uses entire dialogues. Report nominal
95% and Bonferroni-adjusted intervals. Both grouping conventions must pass where
applicable. Families: two selected candidate scorers versus their matched
baseline (zero-shot and supervised); six selected transfer directions; three
automatic correction methods versus snapshot; four PLN comparisons (two controls
in each of automatic/gold arms). Missing family members do not reduce correction.
Other templates, budgets and component analyses are exploratory. Fewer than 20
observations or five independent groups makes a gate inconclusive.

| Gate | Locked target |
|---|---|
| Candidate discrimination | Macro gain >= .05 and both adjusted lower bounds > 0 |
| Shortlist | Known acceptable-sense Recall@K >= .95 at development-selected K in 2/5/10/20; conservative grouped lower bound >= .95 |
| Transfer | Both adjusted MRR difference lower bounds >= -.05 versus target-native, per direction |
| Aliased unknown | Recall >= .70 and precision >= .80, including conservative interval bounds |
| Known grounding | Known coverage >= .20 and accepted error <= .05, including conservative bounds; accepted unknowns are errors |
| Natural correction | Gain >= .10 and adjusted lower bound > 0 over matched snapshot |
| PLN utility | Positive adjusted paired gain over both matched no-reasoning and relational controls |
| Replay | Maximum posterior drift <= 1e-10 |
| Retraction | Retained-state versus full-rebuild maximum difference <= 1e-10 |
| Engineering | Baseline regressions absent, new tests pass, original channel delivery preserved |

Unknown and selective-risk intervals combine clustered bootstrap with a Wilson
reference to avoid certifying zero error from a tiny accepted sample. Empty-alias
recognition cannot pass the aliased-unknown gate. Zero coverage cannot pass.

## Resources and frozen models

The baseline suite and cached refits run in a clean detached checkout with a
15-minute guard. New inference has one six-hour absolute UTC tier starting before
its first forward pass; pauses, retries and final verification forwards consume
that same tier. No clock reset. CPU fitting, evaluation, tests and publication may
continue afterward, but new neural inference may not. Four CPU threads total
for scheduled inference; no GPU. Aggregate experiment RSS <=32 GiB, new Cycle 6
artifacts <=30 GiB, free disk >=30 GiB. Model downloads are pinned, local-only
inference uses safetensors and no remote code, and earlier weights are referenced.
High-width/MRL and provider/generative comparisons are separate deferred or
unauthorized cells, not automatic extensions of this tier. API budget is $0;
CPU, electricity, disk and bandwidth are unmetered.

Use a supervising process with bounded polling and fail-closed termination on
measurement errors, plus absolute-deadline checks before neural batches. Preserve
every resource sample and any observed gap. Forecast remaining complete cells
from measured batches and immutable input order; stop infeasible cells without
substituting a smaller sample. Save atomic, checksummed completed shards. Prioritize
development/calibration, then complete selected primary final inputs, then
controls, natural quality and optional diagnostics. Keep a final-verification
fixture cache and reserve the last ten minutes for fresh-checkout inference.

Candidate models are pinned in [the model manifest](cycle-6-model-candidates.json):

- `cross-encoder/ms-marco-MiniLM-L6-v2` at
  `233902d25c440f23af6f7d6e94d2946bac0bee0a` (Apache-2.0; relevance scalar).
- `cross-encoder/nli-deberta-v3-small` at
  `fa2804872c3b4bd748f38c0185cc85775361e735` (Apache-2.0; contradiction,
  entailment, neutral logits, in that documented order).

These are models trained on relevance/NLI data, not verified WSD experts. Upstream
training supervision is disclosed; "zero-shot" below means no new task fitting.
Reuse the exact selected Cycle 5 Qwen/BGE/Mixedbread 1024D contracts and frozen
768D controls. Native cosine and target-conditioned bi-encoder scores remain
separate views. Any additional parser checkpoint is pinned before execution and
reported as a parser component, never as a substitute for missing coreference gold.

## Fresh data, source grouping and sealing

Primary source: [FEWS](https://nlp.cs.washington.edu/fews/), quotations and dictionary
senses from the 2020-01-01 Wiktionary snapshot. Pin the publisher archive SHA-256
before packaging. Follow publisher research terms and Wiktionary attribution;
do not redistribute raw quotations or definitions in Git. Its source is distinct
from prior SemCor/MASC collections, but shared quoted passages and pretraining
overlap must be audited; pretraining exposure remains unknown.

Recover quotation attribution from the raw quotation metadata, without training
on that raw directory. Original marked occurrence offsets must agree exactly with
the cleaned text. Union multi-gold labels for the same source occurrence; quarantine
conflicting source identities rather than selecting a label winner. Exclude
missing/unrecoverable source attribution from the primary source-group claim.
Normalize whole attribution strings as document-group proxies and disclose that
variant attributions may not prove author/book independence.

Construct a stricter source/expression holdout, not the original FEWS leaderboard
split: independent stable SHA-256 buckets allocate both source groups and
casefolded expression groups to train (20%), calibration (15%), development (15%)
and final (50%). Keep an observation only when both allocations agree. This
prevents expression and declared-source overlap across partitions; label-trained
classifiers therefore test generalization rather than memorized final sense IDs.
Cap by stable observation-ID hash at 5,000 train, 1,200 calibration, 1,200 development
and 5,000 final mentions. Preserve all prior split memberships in provenance.
No selection based on final model performance or desired class balance.

Build the dictionary inventory from all senses belonging to retained input
expressions, plus the first 1,000 other senses by stable ID hash as distractors.
This is explicitly a scoped dictionary inventory, not all Wiktionary senses.
Inventory exposure includes definitions/aliases, never held-out example text.
Hash-withhold 20% of senses and 5% of whole expression aliases before score
selection. A missing sense with remaining lexical candidates is aliased unknown;
an empty lexical set is reported separately. Unknown is calibrated rejection,
not an arbitrary textual candidate. The WSD primary arm receives the dataset's
target occurrence and expression; it is not end-to-end automatic extraction.
Automatic arms must recover spans/aliases from text without these gold fields.

Aim for 5,000 final mentions, 200 ambiguous expressions, 200 multiword mentions,
500 aliased unknowns and 200 genuinely unresolved contexts. FEWS does not supply
genuine unresolved-context gold; do not manufacture that category by withholding
a known sense. Newly authored minimal pairs cover the requested linguistic
interventions, but absent independent human review they remain development or
engineering diagnostics, not fresh confirmatory evidence. Report every shortfall.

Auxiliary fresh WiC source: [WiC-TSV](https://github.com/semantic-web-company/wic-tsv)
at `7bddf326add99eb40a2b85a331deffafead2a73f`, English data under its data-directory
license. Official test inputs lack released labels in the pinned tree: that test
cell is blocked. Use the previously uninspected, labeled official development set
as a separately named auxiliary holdout. Partition official training by expression
hash for fitting/calibration, excluding holdout expression/context overlap. This
is target-sense verification, not the original two-context WiC metric or a
replacement for the primary 5,000-mention gate. Do not select templates on it.

Natural-language dialogue source: [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue)
at `e852981ae34990f4358979625854259302feaa78`, CC BY-SA 4.0. Preserve official
dialogue partitions: hash-cap 1,000 training dialogues, split official development
equally into calibration/development, and hash-cap 2,000 final test dialogues.
Keep complete dialogues. These are crowd-worker paraphrases of simulated tasks,
not unconstrained naturally occurring conversations. Nonempty prior slot-state
changes are correction proxies; deletions, explicit correction cues and gold
action links are reported separately. Aim for 500 correction events without
selecting final dialogues by correction count. No new human agreement is assumed.
Gold annotations are available only in explicitly named oracle arms.

Audit normalized exact and five-token-shingle Jaccard >=.8 duplicates within and
across new sources and against all previous prepared contexts/definitions.
Deduplicate before caps, keep source-prefixed immutable IDs, and assert exact
label-key coverage, occurrence bounds, and no cross-split source/expression/dialogue
collisions. Publish text-free manifests and exclusions. Corpus preparation may
package labels and aggregate coverage; final labels live separately and selection
code must run with those files inaccessible. Commit manifests and selection plus
calibration locks before any final scoring. Integrity failures invalidate affected
scores and require a preserved, locked rerun.

## Candidate scoring, controls and dual views

The scorer batches exact `(context, occurrence, candidate)` triples. Identity
includes model/tokenizer revisions, escaped carrier, offsets convention, input
hash, optional exemplar provenance, budget and output semantics. Output is raw
compatibility with optional contradiction/neutral support, not a posterior or
truth assertion. No silent truncation: report over-budget inputs and abstain.

Development templates: (1) JSON context plus exact target offsets/text paired with
the candidate definition; (2) the same context paired with an explicit statement
that the target occurrence has the candidate meaning. Candidate order is fixed by
concept ID; test reversed/batched order separately. NLI scalar is entailment minus
contradiction; preserve all three logits. Evaluate suffix/prefix switches,
same-token opposite senses, negation, modality, quotation, attribution, distractors,
definition paraphrase/length, shuffled context and swapped definitions. Selection
uses the primary development macro metric; ties use lower measured cost, then
fixed model/template order. Controlled tests do not establish final validity.

Zero-shot controls: native cosine, target-conditioned bi-encoder, token-overlap
score, training lexical frequency with smoothing, candidate-relative margin, and
equal-weight standardized score fusion (normalization fit only on training).
Supervised comparison: shared candidate-feature ridge/logistic classifier versus
candidate scoring with exactly the same retained training labels. No transformer
fine-tuning is presumed. Record actual sense support and label counts. Select the
best matched baseline on development, never on final scores.

Compare K=2/5/10/20 from native and transferred retrieval, their reranked versions,
the complete lexical candidate inventory and an explicitly gold-containing
candidate oracle. Exhaustive lexical scoring is not global exhaustive scoring;
global dictionary scoring is a separate resource-dependent cell. Candidate recall
uses any acceptable known sense. Retrieval failures count in final accuracy. One
source encoder is allowed in source-only transfer; no target query encoding.
Cross-encoders are additional model calls and disclosed even if no target embedding
encoder runs. Keep query, dictionary, reranker and fusion costs separate.

## Alignment and calibration

Reuse verified Cycle 5 training vectors/maps only for byte-identical contracts.
Register reused artifacts distinctly from new fits. At 5k/10k seed 0 compare
orthogonal, ridge, shuffled and random maps for six 1024D directions. Identity is
only a compatible-space positive control. A 50k arm opens only if the corresponding
10k development MRR exceeds 5k by >=.01 and fits within the resource forecast.
Select map/size on development and lock per direction. Frozen 768D evidence is
regression unless fresh inputs complete. Record conditioning, rank, normalization,
hubness, ties and precision. Affine paths include offsets; displacement uses only
the linear part. Routing remains disabled.

Calibration uses only its split: temperature scaling and regularized log-linear
features (absolute/relative compatibility, top margin, contradiction, candidate
count, lexical support, prior and prototype dispersion where available). Select
regularization from .01/.1/1 and temperature from .25/.5/1/2/4 on calibration
likelihood; choose policy and thresholds on development. Threshold grid is
0:.01:1 plus an explicit abstain-all value. Maximize known coverage subject to
development error <=.05; maximize aliased recall subject to precision >=.80.
Infeasible policies abstain. No assumed prior-shift correction.

Report set-valued NLL `-log(sum(p_gold))`, Brier against uniform acceptable mass,
ten-bin ECE, AUROC/AUPRC, risk-coverage and per-subgroup metrics. Record prevalence
shift. Convert calibrated posteriors to likelihood ratios relative to their fitted
candidate prior before ledger combination. Repeated/overlapping contexts share a
correlation group and replace the prior snapshot, rather than multiplying copies.
Calibration confidence, probability and PLN strength/confidence remain distinct.

## Natural observations, PLN and anytime execution

Compare conservative extraction and a pinned local parser with explicit unresolved
coreference/scope, plus gold annotation oracles. No dataset-specific answer rules.
Automatic inputs are text and public schema/training vocabulary only; supplying
gold service IDs or relations creates a separately named oracle, not an end-to-end
automatic arm. Report span/link/scope components only where valid gold exists.
Unavailable coreference or human scope validation is inconclusive.

Compare full-prefix snapshot, independent incremental observations and hybrid
fallback under identical model and annotation budgets. Preserve source/observation
IDs, polarity, modality, timestamp, calibration, correlation and retraction links.
Test candidate changes, replay, restart, out-of-order input, conflicting sources,
atomic withdrawal and transitive invalidation. Report full correction trajectories,
latency and right-censored failures, not only recovered cases.

On a fixed hash-selected natural subset, cross automatic/gold observations with
no reasoning, relational compatibility and actual pinned PeTTa/PLN inference.
Use identical candidates and observations within each triplet. Fit truth conversion
on separate calibration data. Gold relations cannot enter automatic arms. Verify
retained-state versus rebuild with repeated/conflicting evidence and cycles.
If the natural comparison cannot execute, mark utility blocked; authored mechanics
do not pass the utility gate.

Add an opt-in staged policy with fixed-order and development-estimated risk
reduction per cost scheduling. Compare operation budgets 1/2/4 and deadlines
.05/.5/5 seconds where feasible; urgency/consequence constraints are explicit,
not inferred from final labels. Exhaustion/cancellation suspends or abstains.
Checkpointing and resume preserve evidence identities; outputs remain untrusted.
Exercise the actual channel, worker, storage and PLN bridge locally. Hosted LLM
and external actions are not part of this execution.

## Performance and publication

Measure 64/1024/16384 packets with active dependency fanout 1/8/64; compare indexed
updates with full recomputation. Measure warm/cold-object model calls, candidate
batches, matrix application, retrieval, calibration, IPC, journal/checkpoint and
restart separately. Cold-object timing does not imply a cold OS cache. FP64 is
the matrix reference; FP32 must preserve decisions/rankings and posterior error
<=1e-6 to be eligible. No O(1) claim for growing history or dependency fanout.

Publish all planned/attempted cells, explicit failures/blocks/deferred/unauthorized
work, locks, metrics, uncertainty, source/model manifests, leakage/repair census,
resource records, package matrix, reproducible commands and validation. Run full
tests, selected fit reproduction and a small actual inference repeat from a clean
checkout with declared dependency/cache reuse. Keep raw text, weights and large
caches ignored. Commit coherent packages, push without force to the fork, and
verify clean tree plus local/Git-remote/GitHub-API SHA agreement.

## Source-format clarification before packaging

The FEWS source-format inspection displayed the first 16 raw quotation lines and
the first nine official training lines. Those exact contexts are excluded from
every new final population and listed by hash in the inspection receipt; they
are not fresh evidence. No prepared Cycle 6 final set or final scores existed.
For source grouping, remove page/chapter/line/volume/issue details and use
normalized author plus title (or journal title when no article title is given).
Recognized `RQ:` work references form their own stable groups. Unstructured or
unrecoverable citation strings are excluded from the primary source-group claim.
This conservative normalization avoids treating different pages as independent
documents; variant titles/editions remain a disclosed limitation.

## Measurement clarifications before final evaluation

The natural PLN population is the first 64 source-prefixed dialogue IDs by stable
hash in each relevant SGD partition. Its available quality target is candidate
slot-value compatibility with the current annotated state. This is a natural
dialogue binding task, not lexical WSD. Report its automatic/gold ×
none/relational/actual-PLN comparisons separately; lexical WSD utility with gold
relations remains unavailable. Negated-utterance subsets do not supply independent
contradiction or scope gold. Gold observation arms use annotated noncategorical
spans and links, not complete gold-state delivery.

Audit actual production extractor span coverage on the first 64 final dialogues
by source-prefixed ID hash. SGD does not label every semantic span, so unrestricted
span precision/F1 is not identifiable; linked-slot F1 is measured separately.
Correction latency is right-censored at the next incompatible annotated slot
change/deletion or dialogue end. The ledger performance and natural replay
fixtures remain separate from empirical probability calibration.

An exploratory global reranking cell may use the native view with greatest
development global Recall@20 (model-index tie break) and its selected K. It scores
calibration/development/final inputs with the already selected templates; it does
not retrain on final data or replace the primary lexical-candidate endpoint.
Admit complete cells in relevance-then-NLI order only when 1.25 times the observed
75th-percentile seconds per pair, plus 30 seconds, fits the remaining primary tier
after the ten-minute verification reserve. Reuse only byte-identical input scores.
Report blocked/incomplete cells and global-exhaustive omissions explicitly.

The anytime replay uses global development risk reductions and measured amortized
costs. It does not claim learned per-context information gain or wall-clock
guarantees. Actual worker probes at 1/2/4 operations and .05/.5/5 seconds separately
exercise deadlines, cancellation, storage and provisional abstention. The
production policy and all new backends remain opt-in.

The simple relative-margin rejection control retains the ranking of the
development-selected matched zero-shot baseline. Its unknown calibrator sees
only the top-minus-runner-up score margin; its temperature and thresholds use
the same calibration/development partitions. Qwen's frozen final-token view is
the target-conditioned bi-encoder arm; BGE and Mixedbread use explicit native
occurrence-token readouts. These are reused representation contracts with fresh
FEWS encodings, not newly trained bi-encoders.
