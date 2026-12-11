# Cycle 11 work packages and limits

| WP | Implemented and evaluated | Remaining limit |
| --- | --- | --- |
| 01 Baseline/preregistration | 271-test baseline, identical selected cached arrays, actual baseline main; new source-disjoint data and committed selection before final labels | Reused environment and assets; no independent reinstall |
| 02 Contextual chunks | Four policies at 32/64/96; exact/overlap span metrics, nested spans, heads charged to budget | Entity/argument-head gold does not measure full proposition spans; role policy loses entity coverage |
| 03 Event-centered generation | Verbs, selected nominalizations, states, copulas, possessives, coordination, passives, embedding and particles; bounded shared-frame pairs | Parser errors and narrow frame coverage; event candidates miss most document-level benchmark relations |
| 04 Roles | Dependency baseline, composition, trigger/span/label oracles and native head/grouping readback on UP English EWT | Local pretrained SRL unavailable; native-to-PropBank role mapping is approximate and sense-dependent; full argument spans unavailable |
| 05 Native contract | Source-trigger event IDs, scoped n-ary propositions, original source/evidence, native queries and contract-version rejection | New isolated ingest required for pre-composition stages; no automatic migration |
| 06 Recognition/commitment | Lexical, contextual, structural and fused rankings; all unique occurrences, missing spans, retrieval misses and NIL; reversible alternatives; separate post-final native Reference/Hypothesis/role retrieval audit | No calibrated reuse probability or permanent merge; original structural ranking is a bounded dependency proxy; post-final native audit changes no selection or primary gate |
| 07 Coreference | No-link, lexical, frozen baseline, strict/balanced, gold candidates/referents and pinned FastCoref; pair/cluster and coverage-risk diagnostics | Selective rules fail development acceptance constraint; learned model is a separate comparison, not silently selected after final |
| 08 Existence/grounding | NONE/UNKNOWN/ABSTAIN native proposals; pairwise/event/filter controls with identical positives, direction and unsupported counts | Missing labels are not certified negatives; existence probability calibration unavailable; selected event/frozen-feature attachment has authored validation, while natural event comparison uses fixed trigger features |
| 09 Provisional predicates | Stable scoped signatures, no/always/alias/contextual controls, repetition, passive paraphrases, role reversals and withdrawal | Post-lock authored probes expose same-signature bank homonyms sharing a provisional type and calibrate/tune synonyms staying separate; independent sense/identity gold unavailable; no permanent promotion |
| 10 Context and rotations | True shared-window encoding; 256/338/398D relation features; both encoder controls; bidirectional exact atom/relation fits through 25k/50k, FP64/rank/condition/means/hash records | 50k atom cells blocked at 31,229 distinct observations; no event/concept map without matching labels/contracts; native geometry is not improved by coordinate rotation |
| 11 Native feedback | Empty/frozen/relevant/irrelevant/misleading priors; scoped active claims and alternatives; normalized graph/query comparisons | Authored mechanics only; nominalization's extra event prevents exact whole-graph equivalence in one fixture |
| 12 Anytime attention | FIFO/local/graph/event/oracle at recorded operations, elapsed time and native queries; bounded traversal, persistent fairness, cancellation/restart | Event priority shows no operation saving and adds query work on the authored workload; independent task priorities unavailable |
| 13 PLN/revision | Actual nonneutral scoped PLN versus lookup/rules; ownership and explicit agent/patient/time/polarity/attribution/modality correction; exact retained/rebuilt/replay and ordinary main loop | Explicit targeted revision is not general language correction; PLN utility over independent queries and live generative quality remain unmeasured |
| 14 Evaluation/publication | 48 Re-DocRED sources; 96 UP sentences/77 source groups; adjusted source bootstrap; fresh 304-test suite; corpus/refit/neural/main verification and failure/resource receipts | Full contextual labels remain 0/200 messages and 0/100 sequences; blocked research gates do not authorize deployment defaults |

The [environment record](cycle-11-environment.json) lists exact installed versions.
Research and workers use Python 3.11.14; actual main tools also run under system
Python 3.8.10. PeTTa and bridge revisions remain pinned. FastCoref 2.1.6 uses the
previously downloaded MIT checkpoint and offline local tokenizer; no new model
download or remote code is required. Public source licenses and offsets are
documented in the [reproduction guide](cycle-11-reproduction.md).

The source and measurement implementation froze at
`d52db5c32cb6cc6b816c3fa8e26e1aaf2799ac02`. Reporting code added afterward
aggregates fixed outputs and renders figures. Two separately labeled diagnostic
drivers probe authored predicate senses and actual native retrieval after final
access; neither refits, retunes or alters primary final measurements. Execution
status is distinct from acceptance in the
[cell registry](cycle-11-cell-registry.json) and [gates](cycle-11-gates.json).
