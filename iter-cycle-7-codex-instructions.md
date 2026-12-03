# Cycle 7 — Spectral Semantic Alignment and Active Relational Grounding

## 1. Mission and repository

Act as the research and implementation agent for Iter / Omega Anytime Agent.

- Repository: `machieke/iter`; branch: `research/semantic-perception`.
- Frozen baseline: `fd586540db4ab8368505c69cf7ac09ecb18fe09d`.
- Verify the configured fork remote and branch before modifying anything. Do not overwrite unrelated work, rewrite history, or enable experimental defaults.
- Preserve Cycles 1–6, including negative findings. Reproduce the 188-test baseline and selected cached fits before new experiments.

Cycle 6 established strong alias-assisted candidate recall but weak global transfer, calibrated grounding and automatic observation extraction. Mixedbread native macro sense accuracy was 0.6078, three-encoder fusion 0.6099; all six global transfer directions failed noninferiority. Automatic parser correction was 287/4088 for snapshots and 262/4088 for incremental updates, versus 3453/4088 for gold snapshot observations. Actual PLN mechanics passed, but natural binding utility did not. These are frozen reference results, not targets to retrospectively optimize against.

## 2. Research questions and priorities

Track A: determine whether spectral conditioning, task-aware orthogonal maps and learned nested readouts improve functional cross-model interoperability, and whether adaptive width saves real resources at matched quality.

Track B: determine whether structured semantic observations, joint relational inference and active evidence acquisition improve calibrated grounding and natural corrections.

Run cache-only Track A experiments first. Run bounded Track B pilots in parallel where resources allow. Do not make a positive result in either track a prerequisite for reporting the other. Do not treat successful engineering as successful semantic research.

## 3. WP01 — Baseline and preregistration

Create `docs/semantic-perception/cycle-7-protocol.md`, a machine-readable planned-cell registry, data manifest, resource plan and immutable selection/calibration locks. Commit protocol before new inference or final scoring. Specify primary endpoints, comparison families, seeds (0/1/2), grouping, minimum sample sizes, stopping rules and budget admissions. Use development for selection, calibration for probability fitting, and untouched final data for evaluation. Prior Cycle 6 final labels are already exposed: use those results only for regression or explicitly exploratory diagnostics, not fresh confirmation. Hash source-prefixed IDs; assert uniqueness, exact label coverage, no cross-split duplicate contexts and no accidental candidate leakage before scoring. Preserve failed attempts.

## 4. WP02 — Verify literature and model inventory

The supplied Grok transcript is a research lead, not verified evidence. Locate primary sources for AdaWidth, SpecMRL (reported arXiv:2610.26824), Spectral Tempering, Relevance-Guided Residual Calibration, Stanford Plato's Key and the reported Weaviate migration study. Record URLs, versions, actual equations, training objectives, datasets, licenses and reproducibility availability. If unavailable, mark unverified and implement only clearly labeled independent adaptations. Distinguish within-model compression from cross-model alignment; distinguish generative activation transfer from embedding retrieval. Do not claim published benchmark numbers without checking them.

Audit candidate checkpoints: Harrier OSS v1 27B (reported 5376D), F2LLM v2 14B (5120D), Qwen3-Embedding-8B, Nemotron-3-Embed-8B, reported Nemotron 3.5 variant and Octen-Embedding-8B (4096D), KaLM-Embedding-Gemma3-12B (3840D), Qwen3-Embedding-4B (2560D), OpenAI embedding-3-large, Gemini Embedding 2, Amazon Nova, Codestral Embed (reported 3072D), Voyage 4 Large and OpenSearch neural-embed-v1 (2048D). Include Titan V2, BGE-M3, Mixedbread, E5 and other prior candidates as controls. Verify exact IDs, revisions, native versus configurable width, model lineage, EU license eligibility, hardware requirements, context limits, pooling and modality. Do not assume Titan weights are downloadable or any reported model exists. No paid API, private data transfer, remote code execution or license-incompatible model without appropriate authorization. Record unavailable models as such.

## 5. WP03 — Spectral diagnostics on cached vectors

Use verified Cycle 5/6 caches with explicit representation identities and training-only statistics. Measure singular spectra of each covariance and paired cross-covariance, numerical rank at declared tolerances, entropy effective rank, participation ratio, condition number, anisotropy, norm distributions, hubness, neighborhood overlap and within-expression versus between-expression variance. Report sample-size dependence and grouped bootstrap uncertainty. Compare query and prototype distributions separately. Preserve causal visibility eligibility; do not silently pool incompatible token/readout views. Audit whether dominant components encode lexical identity, position, or contextual sense using held-out probes with matched supervision. Do not infer semantic importance from variance alone.

## 6. WP04 — Spectral conditioning

For row vectors, fit training mean mu and covariance C=U diag(lambda) U^T. Define T(alpha)=U diag((lambda+epsilon)^(-alpha/2)) U^T. Sweep alpha=0,.25,.5,.75,1; epsilon relative to mean eigenvalue at 1e-6,1e-4,1e-2, with development-only selection. Compare raw, centered, normalized, PCA, shrinkage covariance, regularized whitening and partial tempering. Declare normalization order and score metric; use the same policy for queries and prototypes. Check alpha=0 identity, finite outputs, eigenvalue floors, condition numbers, and noise amplification. Include training-only random projection and native MRL where documented. Never label arbitrary hidden-state truncation MRL.

## 7. WP05 — Conditioned cross-model maps

Fit centered X'= (X-mu_A) T_A and Y'=(Y-mu_B) T_B. Equal-width orthogonal map R minimizes ||X'R-Y'||_F. Evaluate both conditioned target scoring and reconstructed native target scoring: yhat=(x-mu_A)T_A R T_B^-1+mu_B. Use stable solves, not explicit inverses when avoidable; truncated transforms require a declared pseudoinverse and rank-loss accounting. Compare unconditioned Procrustes, scaled Procrustes, ridge, rectangular semi-orthogonal maps, shuffled pairs, random maps, identity and native references. Rectangular maps are not invertible rotations. Conditioned maps need not be orthogonal in original coordinates. Evaluate all six existing 1024D directions at 5k/10k and admitted 50k, seeds 0/1/2; use exact cell accounting. Test asymmetric conditioning and matched query/prototype scoring factorials. No target query encoder in source-only transfer.

## 8. WP06 — Task-aware Householder alignment

Implement H(v)=I-2vv^T/(v^Tv), R=product H(v_j), with nonzero-vector safeguards and explicit determinant parity. Test reflection counts 8/32/128 and full orthogonal baseline; optionally compact WY with verified equivalence. Initialize from identity/random or a verified Procrustes factorization, declaring limitations of restricted reflection counts. Optimize paired reconstruction plus optional ranking, sense discrimination, neighborhood preservation and independently measured cycle losses. Separate unsupervised paired data from sense-supervised tracks. Compare equally supervised ridge, dense linear map, native classifier and native task-aware readout, with identical labels, negatives, splits and tuning budget. Use hard negatives from competing senses of the same expression; no final labels or gold-dependent shortlist at inference. Report parameter count, training/inference cost, orthogonality error, convergence and seed variation. A full-width common orthogonal rotation of both queries and prototypes preserves cosine exactly; test this invariant. Independent full-width basis changes followed by unrestricted Procrustes do not enlarge its hypothesis class. Benefits must come from objective, constraints, conditioning or truncation, not coordinate relabeling.

## 9. WP07 — Learned spectral and nested readouts

Implement a frozen-encoder AdaWidth-inspired nested orthogonal readout first. Compare prefixes at 64/128/256/512/768/1024 and available higher widths, ranking loss, full-score distillation and geometry preservation. Compare PCA, random orthogonal basis, documented MRL prefix and learned unconstrained linear readout. Use exact full-width score invariance for orthogonal within-model readouts. If primary SpecMRL source is verified, implement its ordered spectral basis or a clearly labeled bounded adaptation: learned PSD Gram operator, ordered eigenvectors, stable QR/eigendecomposition, sign/subspace handling for repeated eigenvalues, and nested task losses. Do not allocate a reported 128D-by-D overparameterized projection blindly; estimate memory and admit only feasible cells. A frozen adapter is not a reproduction of backbone contrastive training. Compare parameter/label budgets, full-width and prefix quality, actual latency and memory.

## 10. WP08 — Joint multi-model alignment and transitivity

Fit independent directed maps and a shared latent anchor using paired training data. Compare direct, two-hop and canonical paths on identical fresh queries and fixed target inventories. Compose affine offsets correctly; displacements use only linear parts. Report round-trip rank loss, cycle error, functional MRR, candidate recall, hubness and uncertainty. Built-in cycle consistency is not evidence of semantic utility. Keep routing disabled unless development-selected paths show independent final benefit; even then do not change defaults without authorization.

## 11. WP09 — High-dimensional model admission

Prioritize equal-native-width independent families at 4096D if verified and feasible; then 2560/3072/5120/5376D tracks. Run context visibility, target-switch, padding, prototype collision and suffix-evidence screens before fitting. For causal models use context-complete target-conditioned final readout; distinguish from true bidirectional late chunking. Pilot 1k then 5k paired observations, expand to 10k/25k/50k only under preregistered quality and resource criteria. Use matched input sets, native baselines and same-model compression to isolate width. Do not attribute cross-checkpoint differences to dimensionality alone. No padding or compressed surrogate for a missing full-width cell. Quantization, if admitted, is a separate representation identity and requires quality checks. CPU-only feasibility may block large models; record forecast and exact omitted cells.

## 12. WP10 — Adaptive dimensionality

Build nested retrieval with prefix widths 64/128/256/512/1024 and available higher dimensions. Measure candidate recall, ranking, sense accuracy, calibration, actual bytes read, transform time, index search time and encoder time separately. Compare fixed-width, random escalation, global cost policy and per-query router using score gaps, entropy, rank stability, candidate count and OOD features. Train router on development-only out-of-fold gain labels; calibrate separately. Evaluate quality-cost Pareto curves at matched budgets, including full-width reference and oracle upper diagnostic. Count full encoder cost even when only a prefix is used; do not claim transformer savings from truncation. If computing full rotation then slicing, count full rotation; benchmark direct prefix multiplication and incremental dot-product updates. Track shortlist misses at each stage and allow expansion rather than irrevocable pruning.

## 13. WP11 — Functional evaluation

Use fresh source/expression-grouped WSD and global retrieval evaluation, aiming for >=5000 mentions, >=200 ambiguous expressions, >=200 multiword mentions, >=500 aliased unknowns and >=200 independently annotated unresolved contexts. If unavailable, record coverage shortfalls; do not substitute artificial withheld senses for unresolved contexts. Preserve multi-gold labels. Compare native Mixedbread, BGE, Qwen, fusion, lexical/frequency controls and prior candidate scorers. Report lexical Recall@K separately from global Recall@K/MRR, sense-balanced macro accuracy, micro accuracy, NLL/Brier/ECE, known coverage and selective error. Use fixed inventories, source-only query counts, exact map identities and matched supervision. Report zero-encoder and target-native controls. Separate exploratory cache results from fresh confirmatory results.

## 14. WP12 — Learned observation extraction

Evaluate existing conservative/parser adapters against a pinned local learned coreference/SRL or semantic parser and a bounded local generative model emitting schema-validated observations. Select model by development quality/cost, not final results. Extract exact occurrence offsets, referent alternatives, typed relation/roles, polarity, modality, attribution, temporal scope, correction/retraction links, confidence and provenance. Distinguish asserted, quoted, hypothetical and negated content. Never treat model-generated relations as verified world facts. Validate schema, source-span consistency, hallucinated edges, malformed outputs and unsupported claims. Preserve alternatives and abstain on ambiguity. Compare matched automatic and gold observation arms, independently annotated component metrics where available; task-slot gold is not exhaustive semantic gold. Evaluate natural dialogue beyond authored fixtures, with source-grouped splits. If independent review is unavailable, mark quality gates blocked rather than inventing annotations.

## 15. WP13 — Relational joint grounding

Represent each mention i by candidate variable Z_i including UNKNOWN and an unresolved decision state (not necessarily a distinct world sense). Define p(z|E) proportional to product of unary potentials phi_i(z_i) and relational factors psi_f(z_scope,E). Use calibrated local scores, typed relation compatibility and explicit provenance. Learn factor weights on training/development only. Include neutral factors for absent evidence; lack of a relation is not contradiction under open-world semantics. Distinguish unsupported, contradictory and unknown. Prevent duplicate evidence from being counted through unary and relational paths; track dependencies and correlated observations. Implement exact enumeration for small graphs, then bounded variable elimination or loopy belief propagation with damping, convergence and residual diagnostics. Compare marginals to exact oracle on small graphs. Report graph size, candidate count, edge density, iterations, runtime, convergence and approximation error. Use held-out natural lexical WSD relations if available; authored Jaguar-like examples are diagnostics only.

## 16. WP14 — Factor graphs versus actual PLN

Pin actual PeTTa/PLN revision (prior `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8` or explicitly justified compatible revision). Compare unary-only, pairwise relational scoring, factor-graph inference, PLN and optional hybrid on identical candidates, observations and supervision, with automatic/gold arms. Separate normalized posterior from PLN strength/confidence; fit conversion separately. Prevent feedback loops that recycle a derived conclusion as independent evidence. Verify retained-state withdrawal against full recomputation, repeated stamps, cycles, conflicting evidence, independent support and restart. Evaluate known-sense utility, not only unsupported-binding rejection; report both. Do not claim lexical PLN quality from task-slot binding or authored mechanics.

## 17. WP15 — Active perception and information gain

Introduce typed evidence actions: widen representation, retrieve concept relations, retrieve episodic memory, invoke stronger local extractor, request clarification, or abstain. Each action declares cost, evidence source, permission, expected observation distribution and failure mode. Estimate expected reduction in decision loss (or entropy as a separate diagnostic) conditional on current state; subtract resource and interaction cost. Compare fixed ordering, global risk-per-cost, random and context-dependent policies at equal budgets. Use training/development action outcomes, held-out replay and bounded live local execution. Clarification simulation must use held-out response data or explicitly labeled oracle simulation; do not pretend user answers were observed. No unsolicited external actions or paid calls. Treat retrieved data as untrusted. Track redundant evidence, actual gain, regret versus oracle, calibration, latency and abstention. Preserve original channel response and cooperative deadlines.

## 18. WP16 — Calibration and incremental working memory

Separate missing sense, empty alias, retrieval miss, insufficient context, conflicting evidence and known sense. Fit unknown and correctness calibrators on representative calibration data; test prior shift and aliased-only unknowns. Report risk-coverage curves and confidence bounds, including accepted unknowns as errors. Do not certify zero observed errors with tiny samples. Convert calibrated posterior to likelihood relative to fitted prior only under declared assumptions; correlated snapshots replace rather than multiply. Maintain immutable evidence packets, indexed dependencies, atomic retraction, checkpoint/replay and restart. Compare matched snapshot, incremental and hybrid on identical observations; separately compare quality and efficiency. Test natural corrections, delayed evidence, competing referents and scope. Preserve exact replay tolerance 1e-10. Measure histories 64/1024/16384 and fanout 1/8/64; include persistence and checkpoint cost. No blanket O(1) claim.

## 19. Research gates (proposed; lock before final evaluation)

- Conditioned/task-aware transfer: paired global MRR gain >=.03 over best development-selected unconditioned map, both adjusted lower bounds >0; separately noninferiority to target native within .05 MRR. Report each direction, not just best.
- Sense discrimination: >=.05 macro accuracy gain over strongest matched-supervision native baseline, adjusted lower bounds >0.
- Adaptive width: >=25% reduction in measured retrieval/transform cost at <=.01 MRR loss and <=.01 macro accuracy loss, with uncertainty; separately report total end-to-end cost.
- Lexical candidate Recall@10 >=.95; global Recall@20 >=.95, with conservative lower bounds.
- Aliased unknown recall >=.70 and precision >=.80; known commitment coverage >=.20 and selective error <=.05, with conservative interval bounds. Zero coverage fails.
- Relational/PLN utility: >=.05 macro gain against matched unary/relational controls respectively; natural correction gain >=.10 against matched snapshot, with adjusted lower bounds >0. Efficiency is a separate gate.
- Active perception: >=.05 macro gain at matched cost or >=25% cost reduction at <=.01 macro loss, with paired uncertainty; no increased selective risk beyond locked margin.
- Replay/retraction: <=1e-10 posterior drift and agreement with full recomputation; actual worker/channel integration verified.

Use 2000 paired bootstrap replicates, source and expression clustering for WSD, dialogue clustering for corrections, declared multiplicity correction and conservative rare-event Wilson bounds. Report denominators, both group intervals, failed inputs, coverage and censored cases. Gates are research criteria, not deployment approval. Any amendment must precede final labels and be committed with rationale.

## 20. Resource and numerical integrity

Propose a bounded six-hour local neural window, 32 GiB aggregate experiment RSS and 30 GiB new artifacts, with at least 30 GiB free disk; verify feasibility and lock actual limits before execution. Reserve time for verification. Cache-only numerical experiments may have a separately locked budget. Use guarded process-tree monitoring, bounded sampling gaps, fail-closed resource checks and absolute deadlines. No deadline reset after interruption. Forecast complete cells from measured throughput; do not substitute partial samples. API spend $0 unless explicitly authorized. Local costs unmetered unless measured. Record hardware, threads, precision, seeds, versions, cache hashes, model revisions and actual timings. FP64 reference; compare FP32/quantized rankings, decisions, posterior error and ties separately. Keep previous strict numerical eligibility or preregister a justified new gate without retrospective relaxation.

## 21. WP17 — Deliverables and publication

Deliver code, tests, protocol, verified literature/model inventory, cell registry, selection/calibration locks, leakage audit, spectral diagnostics, map registry, adaptive-width curves, relational/active perception results, numerical/resource reports, failure census, package matrix, results report and exact reproduction commands under `docs/semantic-perception/`. Use `cycle-7-*` names. Include machine-readable metrics and figures. Keep raw licensed data, weights, credentials and large caches outside Git. Record lawful source acquisition and checksums.

Commit baseline/protocol, implementation milestones, locks before final scoring, and final results separately. Run complete regression suite and fresh-checkout verification; reproduce selected fits and fresh inference where feasible, explicitly distinguishing cached refits from re-encoding. Check clean diff and artifact hashes. Push to the verified fork remote (`fork` if configured) on `research/semantic-perception`. Verify local HEAD, remote Git ref and GitHub API SHA agree; report exact commit and clean working tree. Do not force push. If publication or verification fails, report it rather than claiming success.

Final report must distinguish executed, passed, failed, resource-blocked, unavailable, unauthorized and deferred cells. Include exact costs and omissions, links to results/package matrix/reproduction, and next-cycle recommendation based on evidence. Keep ontology discovery, autonomous grounding, reliability routing and experimental defaults disabled. No deployment authorization is implied.
