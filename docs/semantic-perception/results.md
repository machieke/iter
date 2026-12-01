# Initial semantic perception experiment

Date: 2026-12-01. This is a local CPU smoke experiment, not the specification's
full validation. Reproduction commands are in [usage.md](usage.md). Machine-readable
results and environment versions are in [smoke-report.json](smoke-report.json).

## Design

Three pinned, independently trained checkpoints were run through the native
adapter: [BERT Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2),
[ALBERT Base v2](https://huggingface.co/albert/albert-base-v2) and
[RoBERTa Base](https://huggingface.co/FacebookAI/roberta-base). These models share
some pretraining data; independence of their predictions is not assumed.

The authored fixture corpus contains 60 contexts across 12 ambiguous expressions:
30 alignment-training contexts, 15 calibration contexts and 15 evaluation
contexts. Expressions, concept identities, sentence text, template identifiers
and fixture domains do not cross splits. Known concept definitions, including
held-out identities, are supplied in the retrieval inventory. This is a
disambiguation experiment with known alternatives, not discovery of unseen concepts.

Each context produces both a target-span embedding and a clause embedding from
one native forward pass. Different native dimensions (128, 768 and 768) are
reduced to 16 using independently fitted training-only PCA projections. Six
directional orthogonal maps are then fitted directly on paired training spans.
Projection retention on training data is approximately 93–94% of variance.
These are lossy projected spaces, not evidence for a universal rotation between
the full native spaces.

## Held-out results

| Baseline | Correct / 15 | Accuracy | Macro F1 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 lexical priors | 6 | .400 | .245 | 1.055 | .640 | .000 |
| B1 one native model | 12 | .800 | .771 | 1.017 | .612 | .385 |
| B3 native score fusion | 12 | .800 | .771 | 1.025 | .618 | .387 |
| B4 aligned retrieval | 14 | .933 | .943 | .708 | .392 | .421 |

The coarse B0 ECE is zero because all top probabilities equal aggregate accuracy;
this does not establish useful calibration. B4's better ranking on these fixtures
coexists with poor calibration. No baseline reaches the .8 acceptance threshold,
so selective coverage is zero. B4 chooses unknown for two of three unclear
examples; B1 and B3 choose unknown for none. This is a meaningful limitation, not
evidence that ambiguity has been solved.

Approximate example-bootstrap accuracy intervals overlap: B1/B3 [.60, 1.00],
B4 [.80, 1.00]. These intervals do not account for dependence among expressions
or domains. Only one authored corpus and one deterministic model configuration
were tested. The observed B4 score is not a defensible improvement claim.

B2, B5 and B6 are explicitly **not measured**. The report does not relabel another
baseline as a symbolic, memory or PLN result. Working-memory revision is checked
separately by functional tests and the native worker example below.

## Direct and transitive alignment

On 15 held-out spans, direct BERT→RoBERTa retrieval has Recall@1 .067 and MRR .390.
The independently fitted BERT→ALBERT→RoBERTa path has Recall@1 .133 and MRR .454.
Direct-versus-composed RMSE and three-map cycle RMSE are both approximately .02885
in the projected spaces. Cross-model exact-neighbor retrieval is weak even though
the two-sense fixture classification can work. Cycle consistency alone is not
semantic validation, and no universal transitivity conclusion is justified.

## Native worker demonstration

The persistent SQLite/worker path processed “Someone mentioned the Jaguar.”,
checkpointed its state, restarted, and processed “Its engine is overheating.”
using the three real native models and the small B3 calibration artifact.

| Earlier Jaguar interpretation | Before engine context | After engine context |
| --- | ---: | ---: |
| Animal | .40194 | .40004 |
| Vehicle | .40084 | .41090 |
| Unknown | .19722 | .18905 |

The earlier mention was revised and the preferred candidate changed, but the
evidence remained weak. Evidence confidence stayed at the explicitly configured
0.5; it did not rise merely because three models examined the same context. No
hypothesis was declared grounded. Both messages finished within their 60-second
budgets using four operations each (extraction plus three encoders).

## Validation and remaining work

Automated tests cover character/token mappings, special tokens, incomplete
encoding, direct and affine-composed alignment, reflections, projections, CCA,
ridge, registry integrity, evidence dependence, retraction, invalidated
conclusions, snapshot recovery, queue ownership, cancellation/deadlines, actual
Iter channel subprocess capture, and the optional context transformation.

The full agent's MeTTa loop and actual PLN inference were not executed because
the required PeTTa runtime is absent. The optional spaCy and live HTTP adapters
have not undergone model/provider integration testing. Larger corpora, ontology
seeding, discovery lifecycle, progressive and relational annotations, all seven
baselines, and calibrated computational prioritization remain necessary before
the original acceptance criteria can be met.
