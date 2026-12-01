# Omega Anytime Agent — Model-Independent Semantic Perception

**Version:** 0.1 | **Status:** Proposed experimental architecture | **Audience:** Codex implementation agent

## 1. Objective

Implement a backend-neutral, incremental semantic perception pipeline that converts incoming natural-language channel messages into contextual, probabilistic symbolic representations. Investigate whether independently trained embedding models can interoperate through learned orthogonal transformations. Support contextual semantic chunking, transitive alignment, concept discovery, probabilistic working memory, PLN and anytime refinement. Incoming messages generate evidence, not established facts.

## 2. Repository integration

Before implementation, inspect the existing Omega Anytime Agent, channel ingestion, perception, memory, reasoning, scheduling and backend-neutral module contracts. Reuse existing abstractions and preserve local/remote compatibility. Adapt the conceptual interfaces below to repository conventions. Do not introduce mandatory dependencies on a particular model, database or inference provider. Record architecture decisions and integration constraints. Preserve authorization boundaries for external services, deployments and paid APIs.

## 3. Processing architecture

```text
Channel message → Context assembly → Semantic span extraction
 → Contextual token encoding → Late chunking / span pooling
 → Semantic-space alignment → Candidate retrieval
 → Probabilistic working memory ↔ Anytime PLN refinement
 → Revisable symbolic grounding → Semantic / episodic memory
```

Each stage must be replaceable and independently testable. Support asynchronous execution, cancellation, incremental results and computational budgets through existing scheduling abstractions.

## 4. Context assembly

Retain message ID, channel ID, source ID, timestamp, original content, conversation ID and provenance. Assemble a bounded context from recent messages, relevant episodic memories, active concepts, unresolved references and environmental context. Preserve original-to-assembled offset mappings. Avoid indiscriminate history inclusion.

## 5. Context-aware semantic chunking

Extract meaningful spans without prematurely resolving symbolic identity. Evaluate dependency parsing (e.g. spaCy), noun/verb phrases, named entity recognition, semantic role labeling, coreference and multiword expressions. An optional LLM extraction baseline is permitted, but must not be mandatory. Support overlapping and hierarchical spans.

Example: “The Jaguar needs maintenance because its engine is overheating.” Extract Jaguar, needs maintenance, engine, overheating, its engine, engine is overheating and the causal clause. Propose relationships: Jaguar requires maintenance; Jaguar potentially has an engine; engine exhibits overheating; overheating is the reported cause. Preserve uncertainty and source attribution.

```text
SemanticSpan {
  span_id, message_id, start_offset, end_offset, surface_form,
  span_type, parent_span_ids[], related_span_ids[],
  extraction_confidence, provenance
}
```

Types: ENTITY, CONCEPT, PROPERTY, ACTION, EVENT, RELATION, REFERENCE, NEGATION, QUANTITY, MODALITY, UNKNOWN.

## 6. Contextual semantic encoding

Encode the assembled context before pooling individual spans. For native late chunking: tokenize the complete context, execute one transformer forward pass, obtain contextual token representations, map spans to token indices, pool and produce span embeddings. Compare mean, head-token, weighted, context-sensitive and native pooling. Prefer multiple span embeddings per forward pass.

```text
ContextualEncoder {
  capabilities()
  encode_context(context)
  pool_span(encoded_context, span)
  encode_spans(context, spans)
}
ContextualEmbedding {
  embedding_id, span_id, model_id, model_revision, layer_id,
  pooling_strategy, dimension, normalization, vector[],
  context_reference, provenance
}
```

Support native token-level backends and black-box embedding APIs using explicitly marked target mentions within context. Evaluate the latter separately: it is not equivalent to late chunking. Do not assume different layers, revisions or pooling configurations are interchangeable.

## 7. Cross-model semantic alignment

Select at least three independently trained models, preferably exposing contextual token representations. Train on paired semantic spans covering concrete and abstract concepts, ambiguity, events, actions, relationships, multiword expressions, negation and references. Use compatible dimensions initially or explicitly document projections.

For row-vector matrices X and Y, minimize `||XR - Y||²_F` subject to `RᵀR = I`. Compute `U,S,Vᵀ = SVD(XᵀY)` and `R = UVᵀ`. Evaluate uncentered and centered orthogonal alignment, global scaling, determinant +1 rotations and regularized linear baselines. Orthogonal maps may include reflections unless constrained. For differing dimensions evaluate PCA, shared lower-dimensional spaces, rectangular semi-orthogonal maps and CCA. Measure projection loss and distinguish projections from rotations.

```text
SemanticTransformation {
  transformation_id, source_space_id, target_space_id,
  source_dimension, target_dimension, transformation_matrix,
  source_center, target_center, scale, training_dataset_hash,
  validation_metrics, applicability_domain, version
}
```

Space IDs include model revision, layer, pooling and preprocessing. Register immutable, versioned, reproducible transformations. Initially choose a replaceable reference space; preserve native vectors and provenance during migration. Do not assume universal semantic equivalence.

## 8. Transitive transformations

Test `R_AB R_BC ≈ R_AC` for independently learned maps. Compose complete affine transformations when centering/scaling is used. Evaluate direct versus indirect paths, A→B→C→A cycles, longer paths, domain shift, unseen concepts and preservation of ambiguous senses. Measure cosine similarity, reconstruction error, nearest-neighbor preservation, Recall@K, MRR, classification, composition error and cluster preservation. Cycle consistency is not sufficient evidence of semantic correctness; maps derived from a shared reference may satisfy it by construction.

## 9. Symbolic concept memory

Assign persistent identifiers independent of vectors and aliases. For example, Panthera_onca and Jaguar_vehicle share the alias jaguar but are distinct concepts.

```text
Concept {
  concept_id, aliases[], definitions[], concept_types[],
  semantic_prototypes[], relationships[], evidence_references[],
  confidence_metadata, lifecycle_state, version
}
```

Maintain native and aligned prototypes, contextual variation, dispersion, observations and domain-specific prototypes. Avoid collapsing distinct senses into a single centroid. Seed a limited ontology using WordNet and Wikidata, retaining external IDs and provenance. Support independent concept creation.

## 10. Candidate concept activation

Retrieve by lexical alias, nearest semantic prototypes and contextual relationships; merge/deduplicate and score candidates. Always include an unknown-concept hypothesis. Similarity is not a calibrated probability.

```text
ConceptHypothesis {
  hypothesis_id, span_id, candidate_concept_id, probability,
  evidence_confidence, supporting_evidence[], contradicting_evidence[],
  status, last_updated
}
```

Probability and evidence confidence are distinct quantities.

## 11. Probabilistic working memory

Maintain competing interpretations and revise them as evidence arrives. Illustrative distributions for Jaguar: animal .50, vehicle .45, unknown .05; after “its engine is overheating”: animal .01, vehicle .98, unknown .01. These are not predefined rules.

Support lexical, contextual embedding, cross-model agreement, ontological, relational, episodic, negative, temporal and explicit clarification evidence. Use calibrated Bayesian updates `P(H|E) ∝ P(E|H)P(H)` or calibrated log-linear aggregation. Account for correlated evidence; do not multiply model agreement as independent confirmation. Avoid double-counting repeated context.

Support retrospective revision, coreference reassignment, relationship invalidation, confidence reduction, assertion retraction and dependent conclusion re-evaluation. Preserve evidence history. States: ACTIVE, DEFERRED, PROVISIONALLY_GROUNDED, GROUNDED, REJECTED, SUPERSEDED. Grounding remains revisable.

## 12. PLN integration

Integrate hypotheses with existing PLN truth-value conventions and relationships: inheritance, similarity, membership, implication, composition, part-whole, contextual association, temporal and causal hypotheses. Mechanical-engine evidence supports a vehicle interpretation of Jaguar through relational compatibility. Do not equate PLN strength with normalized posterior probability without an explicit conversion contract. Avoid hard-coded domain rules outside test fixtures. Preserve provenance and uncertainty.

## 13. Anytime semantic refinement

Initially extract spans, invoke one encoder, align vectors, retrieve candidates and return provisional hypotheses. When uncertainty warrants further computation, retrieve context or episodic evidence, invoke another encoder, compare aligned evidence, expand relations or run PLN inference. Stop/suspend at calibrated confidence, low expected information gain, exhausted budget, deadline, cancellation or need for additional context. Unresolved hypotheses are valid outputs.

Investigate priority ≈ expected information gain × relevance / computational cost, accounting for urgency, action consequences and source reliability. Additional evidence may increase uncertainty. Prefer inexpensive evidence that resolves consequential ambiguity.

## 14. Automatic concept discovery

Buffer unresolved observations, detect stable clusters, compare across models, identify distinguishing properties, propose relationships and candidate persistent identities, compare against existing concepts and promote only with sufficient evidence. Support splitting, merging and deprecation. Do not create a concept for every novel vector. Cross-model agreement is supporting evidence, not proof.

## 15. Semantic integrity

Distinguish messages from interpretations, concepts from aliases, vectors from identities, similarity from logical equivalence, claims from facts, hypotheses from verified relations, probability from confidence and correlation from independence. Preserve negation, modality, source attribution and temporal qualifiers. “The mechanic thinks the Jaguar might have an engine problem” must not establish an engine problem as fact.

## 16. Experimental validation

Bootstrap approximately 100 ambiguous expressions, multiple senses, three encoders, several thousand contexts, progressive sequences, unresolved/unknown cases and contradictions. Evaluate a larger alignment corpus (approximately 50,000 spans, subject to resources). Separate alignment training, probability calibration and final evaluation. Hold out sentences, templates, expressions, concept identities and domains to prevent leakage.

### Baselines

| ID | Configuration |
|---|---|
| B0 | Lexical lookup |
| B1 | Single-model contextual retrieval |
| B2 | Single-model retrieval plus symbolic relationships |
| B3 | Independent multi-model retrieval and score fusion, no rotation |
| B4 | Multi-model aligned semantic space |
| B5 | Alignment plus probabilistic working memory |
| B6 | Full architecture with PLN and anytime refinement |

B3 is essential: isolate rotation benefits from ordinary ensembling.

Measure word-sense accuracy, macro F1, Recall@K, MRR, negative log-likelihood, Brier score, expected calibration error, abstention accuracy, unknown detection, cluster quality, cross-model retrieval, retrospective correction, transitivity, latency, memory, computational cost and accuracy versus budget. Report uncertainty intervals and repeated runs where appropriate.

## 17. Acceptance criteria

- End-to-end channel message processing.
- Multiple contextual spans from one native encoder pass.
- Reproducible, registered alignment transformations and at least three participating models.
- Independent direct/transitive evaluation.
- Concurrent concept hypotheses and retrospective revision.
- Unknown concepts do not force incorrect grounding.
- PLN preserves uncertainty and provenance.
- Anytime execution respects budgets.
- Existing Omega functionality remains operational.
- Reproducible comparison against all baselines.

Do not claim improvement unless supported by held-out results. Negative experimental results are acceptable and must be documented.

## 18. Implementation work packages

| Package | Scope |
|---|---|
| WP01 | Inspect architecture, contracts and integration constraints |
| WP02 | Backend-neutral perception contracts, serialization, provenance |
| WP03 | Context assembly and overlapping semantic spans |
| WP04 | Native and black-box encoder adapters |
| WP05 | Late chunking, token mapping and pooling |
| WP06 | Alignment training, preprocessing, evaluation, serialization |
| WP07 | Versioned transformation registry and compatibility checks |
| WP08 | Direct, transitive and cyclic alignment research |
| WP09 | Concept identities, aliases and prototypes |
| WP10 | Lexical/vector candidate retrieval |
| WP11 | Probabilistic working memory and evidence tracking |
| WP12 | Incremental context revision and dependent conclusion revision |
| WP13 | PLN integration |
| WP14 | Budget-aware anytime scheduling |
| WP15 | Unknown buffering and concept discovery |
| WP16 | Datasets, metrics, baselines and ablations |
| WP17 | End-to-end and regression tests |
| WP18 | Research report, limitations and documentation |

## 19. Deliverables

Architecture decision records, module contracts, working implementation, three encoder integrations, alignment utilities, transformation registry, working memory, PLN and scheduling integration, reproducible evaluation corpus, automated tests, benchmark and transitivity reports, ablations, end-to-end demo and developer documentation. Follow existing repository conventions.

## 20. Research questions

1. Is contextual concept geometry compatible across independently trained models?
2. Do semantic distinctions survive transformations?
3. Are independently learned maps approximately transitive?
4. Does alignment improve over independent score fusion?
5. Can grounding avoid a generative LLM per message?
6. Can working memory resolve ambiguity incrementally?
7. Can stable unknown clusters yield new symbolic concepts?
8. Does interpretation improve with additional computation?

## 21. Research references

Verify current implementations and compatibility before adoption.

- [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701).
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987).
- Orthogonal Procrustes alignment, contextual word-sense disambiguation, semantic role labeling, entity linking, coreference, PLN, anytime algorithms and probabilistic calibration.

## 22. Execution mandate

Implement as a coherent experimental extension of Omega, not an isolated demonstration. Prioritize reproducibility, backend independence, semantic integrity and measurable results. Establish where the research hypotheses hold or fail. The desired outcome is an agent that maintains, refines and grounds semantic interpretations across neural architectures without binding symbolic knowledge to a particular model or language.

**Integration limitation:** This specification has not yet been validated against the current Omega repository. WP01 must resolve concrete interface and implementation choices before integration. Rotations are experimental, not an assumed improvement.
