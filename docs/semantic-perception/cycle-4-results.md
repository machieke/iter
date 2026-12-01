# Cycle 4: contextual alignment and incremental grounding

Three of six primary 1024D transfer directions satisfy the locked noninferiority
margin, but none of six primary residual comparisons establish improved
sense-balanced accuracy. Nine of 23 open-set policies meet the unknown target
with both nominal 95% clustered intervals; **none meets the known-commitment
coverage/risk target**. Empty-alias cases explain much of unknown detection, so
this is not reliable withheld-sense recognition. Gold correction gains pass on
two of three authored model diagnostics; natural incremental grounding remains
unestablished. The native 2560D bounded study completed, while the 50k high-width
gate remains resource-blocked. Experimental defaults remain off.

## What was measured

This cycle asks whether a query encoded by one model can retrieve concepts in
another model's fixed native inventory, and whether context changes improve
sense discrimination. Target query inference is zero in source-only transfer.
Exact-pair reconstruction, cycle consistency and lexical retrieval are separate
from sense discrimination and calibrated commitment.

| Local model | Native width | Selected native token view | Alignment samples |
| --- | ---: | --- | --- |
| Qwen3-Embedding-0.6B | 1024 | layer 21, first token | nested 1k/5k/10k/25k/50k, three seeds |
| BGE-M3 | 1024 | layer 24, first token | same |
| mxbai-embed-large-v1 | 1024 | layer 24, last token | same |
| Qwen3-Embedding-4B | 2560 | layer 4, first token | 1k/5k, seed 0 |
| BERT / RoBERTa / MPNet controls | 768 | frozen Cycle 3 layer-1 views | 5k/50k, seed 0 |

The three 1024D checkpoints are independent families. Qwen 0.6B and 4B are
related. Full widths are actual native representations, not padded 768D vectors.
The 2560D track completed its bounded 5k selection and all final query inputs,
but cannot satisfy the preregistered 50k high-width gate. Its 512 calibration
observations differ from the primary models' 2,400. All inference used local
float32 weights; no quantization or live API calls were used.

The primary grid contains 90 full-width fits and 48 controls. Further fits cover
PCA/random projections, residuals, displacements, within-expression context
shuffles and canonical alignment. There are 351 main fit/probe entries: 348
alignment matrices and three supervised sense probes. The separate legacy grid
has 12 fits. Development selection adds 60 transfer fits (48 primary and 12
high-width), which are not final evaluation fits. Auxiliary output fits and all
scored methods are enumerated in the [cell registry](cycle-4-planned-cells.json).

The strict source-disjoint track has **2,660 mentions in 17 SemEval 2013/2015
documents**: 1,134 known, 1,526 unknown and 166 multiword mentions. Its primary
sense-balanced endpoint covers **78 expressions, 176 senses and 426 mentions**.
It misses the targets of 5k strict final mentions, 200 ambiguous expressions and
200 multiword mentions. The supplementary Senseval 2/3 collection brings the
combined total to 6,791 mentions, 3,184 known, 3,607 unknown, 322 multiword mentions
and 289 ambiguous expressions; it does not repair strict source coverage.
The separate WiC final task has 773 natural pairs, not 500 controlled minimal edits.

Queries use provided corpus spans and lemmas. Rarity means at most five training
occurrences in the fixed 50k seed-0 sample; unseen expression means absent from
the union of the primary training samples, not unseen in pretraining. The audit
finds no cross-split document or normalized-context collisions, and no overlap
with previously inspected Cycle 3 query contexts. However, 200 reserved-expression aliases
remain in the inventory and expose 66 final mentions. Withholding annotated
training targets is not complete lexical withholding.

**Final-label repair:** the first scoring attempt was invalid. Raw IDs reused by
the WSD sources caused 1,928 label records to be overwritten. It was stopped and
preserved separately. Source-prefixed observation/context IDs, uniqueness checks
and exact label coverage restore the correct data. All non-final rows, query
text/spans/positions, inventory entries, cached vectors, fitted matrices,
calibration inputs and method identities are unchanged. The correction was
committed at `6e7067e` before rescoring; all results here come from that corrected
run. No representation, threshold or gate was reselected after seeing scores.
See the [repair record](cycle-4-corpus-id-repair.json) and
[evaluation start](cycle-4-evaluation-start.json). This openly documented repair
supersedes the invalid attempt; it is not a new untouched blind evaluation.

## Contextual specificity and calibrated decisions

All tables below use the corrected strict source track. Ungated MRR is conditional on the 1,134 known observations; macro sense accuracy uses the 78 expressions with multiple observed known senses. Alias gating uses the supplied corpus lemma.

| Native reference | Ungated MRR | Gated known accuracy | Macro sense accuracy |
| --- | ---: | ---: | ---: |
| Qwen 0.6B | 0.332 | 0.429 | 0.287 |
| BGE-M3 | 0.406 | 0.349 | 0.256 |
| Mixedbread | 0.340 | 0.448 | 0.371 |
| Qwen 4B | 0.410 | 0.400 | 0.254 |
| Supervised lexical prior | 0.010 | 0.560 | 0.257 |
| Three-native score fusion | 0.430 | 0.425 | 0.343 |

The lexical prior uses 50k sense counts and is a supervised baseline. It exceeds the native models on overall known accuracy, while Mixedbread improves the sense-balanced endpoint. Three-encoder fusion is not uniformly better than individual models or source-only transfer.

| 1024D source → target | MRR | Target-native MRR retention | Macro sense accuracy |
| --- | ---: | ---: | ---: |
| Qwen 0.6B → BGE-M3 | 0.477 | 117.4% | 0.275 |
| Qwen 0.6B → Mixedbread | 0.451 | 132.7% | 0.372 |
| BGE-M3 → Qwen 0.6B | 0.007 | 2.0% | 0.191 |
| BGE-M3 → Mixedbread | 0.408 | 120.0% | 0.383 |
| Mixedbread → Qwen 0.6B | 0.003 | 1.0% | 0.178 |
| Mixedbread → BGE-M3 | 0.212 | 52.3% | 0.255 |

These are the preregistered 50k, seed-0 centered orthogonal maps. Retention above 100% is possible because the source query representation can work better with the target inventory than that target’s own selected query view. It is not a claim that the models are interchangeable.

Ridge improves BGE→Qwen MRR from 0.0068 to 0.246 and Mixedbread→Qwen from 0.0033 to 0.135, but lowers Qwen→BGE from 0.477 to 0.323. Positive least-squares scaling collapses the two Qwen-outgoing directions to about 0.002. Identity, random and shuffled controls span MRR 0.0008–0.0054. No single map variant wins in all directions; the locked primary gates are not reassigned to a better final-scoring variant.

| Direction | Absolute macro accuracy | Centroid/raw residual | Hybrid | Development residual weight |
| --- | ---: | ---: | ---: | ---: |
| 0 → 1 | 0.275 | 0.185 | 0.275 | 0.00 |
| 0 → 2 | 0.372 | 0.218 | 0.372 | 0.00 |
| 1 → 0 | 0.191 | 0.158 | 0.191 | 0.00 |
| 1 → 2 | 0.383 | 0.303 | 0.383 | 0.00 |
| 2 → 0 | 0.178 | 0.127 | 0.178 | 0.00 |
| 2 → 1 | 0.255 | 0.298 | 0.295 | 0.25 |

Direction codes are 0: Qwen 0.6B, 1: BGE-M3, 2: Mixedbread. The gate uses the fixed centroid/raw residual family; isolated/neutral references and normalization orders are separate exploratory ablations. Several hybrids choose zero residual weight on development.

| Model | Definition-prototype MRR | Training-prototype MRR | Definition macro accuracy | Training-prototype macro accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen 0.6B | 0.332 | 0.598 | 0.287 | 0.420 |
| BGE-M3 | 0.406 | 0.660 | 0.256 | 0.448 |
| Mixedbread | 0.340 | 0.534 | 0.371 | 0.451 |

Training-example prototypes improve retrieval and sense accuracy, but use sense annotations from the 50k training sample; they are not an unsupervised substitute for definitions. The matched-label linear probes reach 0.639–0.650 known accuracy and 0.334–0.364 macro sense accuracy. They are diagnostic references, not mathematical upper bounds. Better closed-set scores still do not close the commitment-risk gate.

[Native/transfer matrix](figures/cycle-4-transfer.svg) · [Residual ablations](figures/cycle-4-residuals.svg) · [Open-set and risk-coverage](figures/cycle-4-open-set.svg)

At development-selected thresholds, no native model reaches the known-commitment target. Selective error includes accepted unknown observations as false grounding; it is not error measured only among correctly recognized known cases.

| Native model | Unknown precision | Unknown recall | Known commitment coverage | Selective error | Ambiguous-known coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 0.6B | undefined | 0.0% | 9.3% | 59.7% | 0.0% |
| BGE-M3 | undefined | 0.0% | 10.1% | 62.6% | 0.0% |
| Mixedbread | undefined | 0.0% | 11.2% | 61.4% | 1.6% |
| Qwen 4B (512 calibration cases) | 100.0% | 76.7% | 9.9% | 62.2% | 0.0% |

“Undefined” precision means no unknown predictions. The primary models had no
feasible 80%-precision unknown rule on development, so their locked sentinel
threshold predicts no unknowns. Known alternatives are mostly left uncommitted:
Qwen/BGE/4B have zero coverage on the 426 ambiguous-known mentions; Mixedbread
covers 1.64% with 28.6% error within that known-only subset. Fixed .8 coverage is
9.35%, 9.52%, 10.67% and 9.35% respectively, with roughly 59–61% selective error.
Zero or tiny coverage is not safety success.

Mixedbread-native's known coverage has nominal 95% document/expression clustered
intervals of 7.9–15.1% / 7.6–15.5%; its selective-error intervals are 52.1–71.2% /
51.7–71.5%. Qwen 4B's unknown recall intervals are 72.0–81.2% / 72.5–80.5%, with
precision 100% in both. All reported policies, proper scores, .8 results,
risk-coverage points and clustered intervals are retained in the complete results.
Accuracy accepts any annotated in-inventory sense; proper scores use the first
acceptable in-inventory label as their canonical target.

The [coverage audit](cycle-4-calibration-coverage-audit.json) explains a major
limitation: development and calibration are restricted to training-chosen
expressions, have **zero empty-alias cases**, and contain 176/2,400 and 184/2,400
unknowns (7.3% and 7.7%). The strict final unknown prevalence is **57.4%**. Of its
1,526 unknowns, 1,171 have no inventory alias and only 355 have candidate aliases.
Counting the empty-alias cases alone yields 100% precision and 76.7% recall—the
same cases predicted unknown by native 4B. This descriptive coverage calculation
is not a newly selected threshold and does not demonstrate withheld-sense
recognition. The large shift and difficult aliased unknowns remain unresolved.

## Width, geometry and representations

For Qwen 0.6B→BGE, three-seed mean MRR under training-only PCA rises from
0.012 at 16D to 0.111 at 64D, 0.326 at 128D, 0.440 at 256D and 0.471 at 512D;
768D/1024D give 0.472/0.470. Random projections reach 0.404 at 512D and 0.470
at 1024D. Full width helps greatly relative to severe compression, but gains
level off around 512D in this direction. BGE→Qwen remains weak even at full
width (three-seed mean 0.007 MRR). The full-width PCA map agrees numerically
with its seed-0 native counterpart; differences between a three-seed mean and
a seed-0 reference are not an implementation discrepancy.

The 2560D bounded transfer MRRs are:

| Source → target | MRR | Macro sense accuracy |
| --- | ---: | ---: |
| Qwen 4B → Qwen 0.6B | 0.007 | 0.187 |
| Qwen 0.6B → Qwen 4B | 0.024 | 0.252 |
| Qwen 4B → BGE | 0.327 | 0.190 |
| BGE → Qwen 4B | 0.314 | 0.205 |
| Qwen 4B → Mixedbread | 0.369 | 0.206 |
| Mixedbread → Qwen 4B | 0.190 | 0.208 |

These are 5k, seed-0 results. The Qwen pair is related; the other two family
comparisons are independent. Compressing Qwen 4B to 1536/2048D with PCA retains
about 0.329 MRR into BGE versus 0.327 at native 2560D. The reverse gives
0.307/0.315 versus 0.314. There is no demonstrated gain from the remaining
native coordinates in these cells, and the 50k high-width gate remains blocked.

Documented MRL is tested only on final outputs. Instructed Qwen 0.6B reaches
0.028 MRR at 64D, 0.056 at 512D and 0.057 at 1024D. Mixedbread reaches
0.068 at 512D versus 0.071 at 1024D. The separately completed, **unprompted**
Qwen 4B final-output curves rise from 0.019 at 64D to 0.040 at 2560D. These
whole-message inputs do not identify the annotated target. Their low absolute
scores cannot be repaired by describing them as late chunking. All full
marked-target quality cells are resource-blocked; only their diagnostic cases ran.

Fresh frozen-view 768D controls reach MRR 0.490 / 0.396 / 0.464 for
BERT/RoBERTa/MPNet, with macro sense accuracy 0.226 / 0.216 / 0.241. The new
checkpoints do not uniformly improve retrieval MRR. Different model training,
architecture and selected layers prevent attributing differences to width alone.

[Sample curves](figures/cycle-4-samples.svg),
[compression curves](figures/cycle-4-dimensions.svg),
[high-width curves](figures/cycle-4-highwidth.svg),
[MRL curves](figures/cycle-4-mrl.svg), and
[singular spectra](figures/cycle-4-spectra.svg) are standalone figures.
The sample/dimension bands are three-seed ranges, not confidence intervals;
the full native reference in the dimension plot uses seed 0.

All six 50k primary cross-covariance matrices have numerical rank 1023, with
effective rank approximately 106, 121 or 233 depending on the family pair.
Their orthogonality errors are around 1.6e-13. A large native vector and an
accurate orthogonal constraint therefore do not establish uniquely identified
semantic coordinates. Rectangular maps obey the appropriate row/column
semi-orthogonality constraint; they are not invertible rotations. The
wide-to-narrow trace-maximizing solution is not a general anisotropic
least-squares optimum.

Nine padding checks pass at tolerance 1e-4. The causal Qwen token state is exactly
unchanged when evidence is appended after the target in the diagnostic; its
final-output and marked-target representations can change. BGE and Mixedbread
token states also change with suffix evidence. This separates causal token
pooling from whole-message final outputs. Target repositioning changes more
than evidence access, so its score is not a clean causal effect. Fixed neutral
carriers are not matched to each query's original position. Case and context
window diagnostics use development cases; there is no isolated span-length
intervention or syntactic-head pool.

The [inventory-only audit](cycle-4-prototype-context-audit.json) finds 900
identical-head groups spanning 4,952 prototypes. Definitions follow the head at
position zero. For both selected Qwen first-token views, the largest within-head
relative L2 difference is below 8.2e-7: the definition is causally invisible.
Median cosine distance is approximately zero. In intended document outputs,
Qwen 0.6B's median maximum within-head cosine distance is 0.321. Distinct final
outputs therefore address this specific visibility limitation, but distinctness
alone is not successful sense grounding. Alias candidates can also have different
canonical heads, so this census is not a claim that every alias-gated candidate
set contains identical vectors.

On the separate WiC task, native accuracy is 61.1%, 59.4% and 64.3% for
Qwen 0.6B, BGE and Mixedbread. Transfers into Qwen from the latter two fall to
47.3% accuracy / 50.0% balanced accuracy. Other directions mostly preserve the
source's performance. Expression-clustered intervals and twelve exploratory
paired comparisons are in the [auxiliary results](cycle-4-auxiliary-results.json).
These natural pairs are not a controlled minimal-edit benchmark.

The lexical probe uses 1,000 expression classes and 33,006 eligible mentions
from the same 50k training sample; its final closed-vocabulary coverage is 45.3%.
Absolute-vector accuracy is 68.5%, 73.5% and 54.6%, while centroid residuals give
zero. **This linear probe degenerates by construction:** subtracting each
lexeme's training mean removes the class-mean cross-moment used by the linear
least-squares probe. Zero accuracy is not evidence that nonlinear lexical
information is absent, nor that the remaining representation is semantic.

Geometry can also mislead: BGE→Mixedbread has 0.942 exact-pair MRR on the frozen
1,000-query diagnostic, while BGE→Qwen has 0.013 despite paired cosine 0.613.
The narrow→wide→narrow high-width return cycle has essentially perfect cosine,
but the wide→narrow→wide cycle retains rank only 1024 of 2560. Such consistency
can follow algebraically from the maps. Direct, independent two-hop, return-cycle
and canonical functional results are published separately; reliability routing
remains disabled. The typed registry validates paths on development only.
Applying a fitted context-transition map to centroid residuals remains an
exploratory functional test, not natural progressive-evidence grounding.

## Incremental evidence and the actual worker

On four held-out authored expressions, gold correction/retraction improves over
snapshot accuracy by 0.875 for BGE (95% expression interval 0.625–1.000) and
0.625 for Mixedbread (0.500–0.875). Qwen's gain is zero. Its causal target-state
changes are zero in these suffix-evidence fixtures, so displacement evidence is
blocked rather than treated as informative. Replay drift is zero.

These are gold-annotation results. For BGE, the optional automatic adapter's
correction accuracy is 0.25, versus 1.00 with gold annotations and 0.125 for the
snapshot. The experiment does not validate natural dialogue coreference,
correction, source reliability, negation, modality or scope. The ledger models
all clues from one speaker as one conservative correlation group; it does not
assume that overlapping contexts are independent observations.

The real persistent worker uses one Qwen source encoder and fixed Mixedbread
target prototypes. It completes four jobs, persists/replays evidence, restarts
with zero drift across three compared hypotheses, and records zero target query
encodings. Its two-concept inventory and four calibration examples test wiring,
not large-inventory quality. Moving transformation hashing out of the per-span
loop reduced measured warm job times from 78/125 seconds to 5.2/6.2 seconds;
the report preserves the original measurements and failed empty-comparison
fixture. Per-span and post-encoding deadline checks now enforce the budget.

Affected-hypothesis revision is local, but ledger copies/dependency scans still
scale with history: the 1024-packet fixture uses about 3.06 MB and takes 0.189 s
median for its last 32 revisions, versus 0.011 s at 64 packets. This is not a
constant-cost update claim.

Actual PeTTa/PLN.Query inference was reproduced from a clean checkout at
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. Relational truth changes from
`(stv 0.857 0.72)` before correction to `(stv 0.9035 0.81)` after explicit
withdrawal/rebuild and correction; alternative and withdrawn queries are empty.
The authored conversion uses separate training/held-out fixtures, and normalized
candidate posterior remains distinct from PLN strength/confidence. This does
not establish natural-language truth calibration or a long-running PLN cache's
retraction semantics. The full hosted-LLM agent loop was not invoked.

## Cost and reproducibility

For twelve fixed short development queries on the shared CPU, median latency is
1.046 s for native source, 0.708 s for native target, 0.990 s for source-only
transfer, 1.641 s for two-native fusion, and 2.286 s for three-native fusion.
Source-only transfer saves encoder passes against ensembles but is not faster
than the native target in this measurement. These timings exclude worker IPC
and calibration. Fresh model-object loading is measured; OS file caches were
not flushed.

Only 9 of 12 selected maps pass the declared FP32 vector tolerance of 1e-4.
The failures are Qwen 0.6B→BGE, Qwen 0.6B→Mixedbread, and Qwen 0.6B→Qwen 4B,
with maximum absolute errors 0.00148, 0.000981 and 0.00629. Score differences
remain at most 5.37e-7, yet argmax changes affect 17.8% of BGE→4B and 16.4% of
Mixedbread→4B development queries. Near-tied causal prototypes make ranking
sensitive even when vector error passes the tolerance. Final study scoring
uses the locked float64 affine map followed by float32 cosine scores; the FP32
matrix path is not a validated universal replacement.

The run used an Intel Xeon W-2225 CPU (four physical/eight logical cores), about
78 GiB of host RAM and no usable GPU driver. The declared limits were 48 GiB RSS
and 80 GiB of new artifacts. The sampled maximum aggregate RSS was 35.77 GiB
across 155 command-filter samples from 16:10–18:44 UTC; this is neither a
continuous peak nor complete descendant/cgroup accounting. The final artifact
snapshot is 42.75 GiB, including retained invalid-attempt evidence, below the
disk budget. Primary/high-width encoder cutoffs were 18:16:15 / 18:41:58 UTC;
uncompleted marked-target extraction was stopped and preserved. Fitting and
scoring continued without further encoder inference. **API spend was $0**;
existing local CPU billing was not metered.

The full suite has **133 passing tests**, versus 83 at the frozen baseline.
Fresh checkouts reproduce the corrected corpus and WiC manifests exactly, and
all six selected 50k primary plus six bounded 5k high-width fits have maximum
error 0 at the declared 1e-8 tolerance. These checks reuse the installed
environment and verified cached vectors; they are not independent re-encoding
or dependency-reinstallation claims. See the [validation record](cycle-4-validation.md)
and [resource report](cycle-4-resource-report.json).

The publication contains 776 main scored methods and 114 paired comparisons,
19 auxiliary output/MRL methods, nine WiC methods and 15 legacy scored methods.
Alongside 351 main fit/probe entries are 12 legacy and ten auxiliary fitted maps.
The cell registry has 879 distinct entries: 816 completed, 27 blocked by resources,
16 deferred for resources, ten deferred, eight not run without authorization,
and two deferred for implementation. Completed means executed, not a passed gate.
Nine figures are supplied in both SVG and PNG formats.
The complete results archive references full singular spectra in the separate
[fit manifest](cycle-4-fit-manifest.json.gz), avoiding repeated spectrum arrays.

## What remains unestablished

The requested controlled minimal-edit dataset, natural progressive corrections,
matched-position neutral references, prototype-dispersion open-set feature,
additional independent high-width families, 4096D checkpoint and live APIs did
not run. The planned-cell registry records each omission. API transport tests
are mocked and cannot establish provider behavior or quality. Compatible Voyage
spaces are not an executed positive control.

The strict new-source benchmark is smaller than the target. Cross-checkpoint
768/1024/2560 comparisons change pretraining and selected representation as
well as width; only within-model compression isolates the projection treatment.
Expression and source coverage are not pretraining novelty. The annotated span
and lemma inputs avoid runtime span/lemma errors and must not be presented as an
end-to-end language-understanding benchmark.

Perception, evidence packet mode, reliability routing and automatic concept
promotion remain disabled by default. These research gates do not authorize
ontology expansion or deployment. Earlier reports remain intact.

The next research priority is a representation whose target state can see its
disambiguating evidence, calibration with representative aliased unknowns, and
natural correction sequences with separately measured automatic annotations.
These address the observed failures before adding ontology-discovery features.

See the [work-package matrix](cycle-4-package-matrix.md),
[locked protocol](cycle-4-protocol.md), [complete numeric results](cycle-4-results-complete.json.gz),
and [reproduction guide](cycle-4-reproduction.md).
