# Cycle 6 package matrix

Cycle 6 adds opt-in candidate evidence, calibrated rejection and staged execution
while testing the limits of existing cross-model alignment and evidence updates.
Implementation, measured research outcomes and missing evidence are separate.
The [results](cycle-6-results.md) contain the locked gates; a completed experiment
does not imply a successful gate. No routing, semantic grounding or ontology
promotion default is enabled.

| Package | Delivered implementation and measurement | Scope and remaining limitation |
|---|---|---|
| WP01 Baseline/preregistration | Clean frozen-baseline tests and cached refits; committed protocol, immutable job attempts and committed selection/calibration locks | Cached refits reuse prior neural representations; fresh Cycle 6 forwards are reported separately |
| WP02 Fresh evidence | 5,000 final FEWS mentions, source/expression grouping, 868 aliased withheld-sense examples, 587 multiword mentions; 2,000 SGD dialogues with 4,088 state changes; 38 auxiliary WiC-TSV inputs after overlap exclusion | Zero genuinely unresolved gold contexts; no independent human review. WSD uses given target occurrences; SGD is paraphrased task dialogue, and state changes are correction proxies |
| WP03 Candidate scorer | Backend-neutral exact-occurrence requests; pinned relevance and NLI classifiers, two development templates, batched scores/costs, explicit over-budget failure; target-conditioned Qwen bi-encoder; lexical/frequency/native/fusion and matched-label linear controls; margin-only rejection control | Raw compatibility is neither a posterior nor world truth. Authored interventions and carrier paraphrases lack independent semantic annotation |
| WP04 Dual views | Exact representation identities; native and source-only transferred retrieval; K=2/5/10/20, lexical exhaustive scoring, gold-containing candidate oracle, and separately costed global shortlist reranking | Alias-assisted lexical WSD differs from global dictionary retrieval. Cross-encoders are additional model calls. Global exhaustive scoring is deferred |
| WP05 Alignment | Six 1024D directions, 5k/10k orthogonal/ridge/shuffled/random pilots, conditional 50k expansion, selected fresh-input evaluation, same-space identity controls, rank/conditioning/hubness and FP32 checks | Prior training vectors/maps are explicitly reused. All six global transfer directions fail noninferiority against native MRR .534–.582; lexical shortlist recall does not establish global interoperability. Fresh 768D and 2560/4096D/MRL studies remain separate deferred cells |
| WP06 Observations | Replaceable conservative/parser adapters; actual spaCy entities/dependencies; attributed unresolved referent/correction alternatives; natural exact span/link scores and production-extractor coverage audit | No learned coreference resolver or independently validated referent/scope gold. SGD slot annotations do not identify unrestricted semantic-span precision/F1 |
| WP07 Evidence ledger | Candidate posterior-to-prior likelihood conversion; correlated snapshot replacement; existing immutable indexed packets, replay, withdrawal and restart; matched observation-based snapshot/incremental/hybrid state trackers and censored correction trajectories | Natural state decisions use calibrated observation weights. The natural ledger replay fixture uses structural 4:1 support and does not establish empirical posterior calibration; the snapshot tracker is a latest-observation prefix summary, not a new transformer pass over every prefix |
| WP08 Calibration | Calibration-only temperature/log-linear conversion; development thresholds; proper scores, aliased-unknown precision/recall, grouped/Wilson bounds, risk/coverage and accepted-unknown errors; explicit failed-input penalties | Candidate-score dispersion is included; independent prototype-geometric dispersion is not evaluated. Hash-withheld prevalence is artificial, and unresolved meaning is a different target |
| WP09 PLN quality | Actual pinned PeTTa queries, automatic/gold observations × no reasoning/relational/PLN controls on fixed natural subsets; separate truth conversion; retained/rebuild withdrawal checks; cyclic/repeated/independent-support and persistent-worker regressions | Natural quality target is slot-value binding compatibility. Its unsupported-binding rejection cannot establish lexical missing-sense detection. Natural lexical WSD PLN utility and independently labeled contradiction/scope remain unavailable |
| WP10 Anytime | Opt-in fixed/adaptive risk-per-cost selection with explicit urgency/consequence; development-only estimates; matched cached budget replay; actual worker operation/time probes, channel, SQLite, cancellation/repeat/restart checks | Global development gains are not per-context information gain. Cached modeled costs are not wall-clock guarantees. No evidence-acquisition service, hosted LLM loop or external action is claimed |
| WP11 Performance/integrity | 64/1,024/16,384 packet histories × fanout 1/8/64; indexed/full-recompute comparisons; serialization, SQLite and restart costs; actual inference/worker timings; FP32/FP64 decisions/orderings; bounded-gap aggregate resource guard | Sampled RSS is not a continuous maximum. Shared-machine contention affects timing. Persistence/fanout scale with work; no blanket O(1) claim. Numerical eligibility is reported per view/direction |
| WP12 Gates | Frozen thresholds, denominators, 2,000 grouped bootstrap replicates, explicit multiplicity families and conservative rare-error bounds | All final outcomes remain descriptive research gates, not deployment approval; unavailable annotations are not repaired by easier surrogate claims |
| WP13 Publication | Protocol, results, matrix, reproduction commands, machine-readable metrics/locks/manifests, leakage audit, failure census, cell/resource accounting and validation receipts; fork publication with three-SHA verification | Raw licensed text, model weights, credentials and large caches remain outside Git; reused assets/environment are disclosed |

The production changes are concentrated in
[`candidate.py`](../../perception/candidate.py),
[`candidate_calibration.py`](../../perception/candidate_calibration.py),
[`observations.py`](../../perception/observations.py),
[`anytime.py`](../../perception/anytime.py),
[`pipeline.py`](../../perception/pipeline.py) and
[`worker.py`](../../perception/worker.py). Candidate backends require exact
calibration identities; stored state also binds the configured candidate
calibration and anytime policy. Failed or incomplete inputs cannot silently
produce a partial calibrated candidate distribution. The worker preserves the
candidate calibrator's fitted unknown prior across conversation resets.

The [full cell registry](cycle-6-planned-cells.json) records every planned map,
template, budget and omission. [Repairs](cycle-6-repairs.json) preserve source-ID,
WiC packaging, dirty-runtime preflight and natural binding-label corrections.
The [failure census](cycle-6-failure-census.json) keeps execution errors distinct
from unsuccessful research gates. Earlier Cycle 1–5 reports remain unchanged.
