# Cycle 4 validation record

These checks validate implementation, provenance and reproducibility within the
recorded environment. They do not turn an unmet research gate into a pass.

| Check | Executed result | Evidence / scope |
| --- | --- | --- |
| Frozen Cycle 3 suite | 83 passed | Isolated checkout at `22ad7e194683483b33b6f5c9d53d533df4f4ac30`; existing semantic environment. |
| Frozen selected 768D fit | Passed at 1e-6; maximum score error 2.98e-8 | [Baseline reproduction](cycle-4-baseline-fit-reproduction.json). |
| Latest clean source checkout suite | 133 passed in 7.93 s | Publication revision `9498a33`; [fresh test log](cycle-4-fresh-tests.json). |
| Archive-backed corpus reproduction | Exact manifests, row/inventory/label hashes and WiC package hashes | Corrected fresh checkout at `6e7067e`; [reproduction](cycle-4-fresh-reproduction.json). Preparation reads labels only to rebuild deterministic packages. |
| Six selected native 1024D, 50k fits | All exact, error 0; tolerance 1e-8 | Same fresh checkout, cached training inputs; model forwards were not repeated. |
| Six selected native 2560D, 5k fits | All exact, error 0; tolerance 1e-8 | Clean checkout at `a64da12`; [high-width reproduction](cycle-4-highwidth-reproduction.json). |
| Primary matrix/probe audit | 321/321 entries verified | [Audit](cycle-4-primary-fit-audit.json): checksums, finite values, dimensions and zero target-query pass declarations. |
| Additional high-width map audit | 30/30 entries verified | [Audit](cycle-4-highwidth-fit-audit.json); same checks. |
| Local encoder padding | Nine checks pass at 1e-4 | Preserved diagnostic reports for three primary models and three representation tracks. |
| Actual early-exit parity | Legacy three-model and selected high-width checks pass | Frozen intermediate states; Qwen final RMSNorm is removed only for an earlier-layer exit and restored for a full pass. |
| FP32 matrix application | **9/12 pass; three fail at 1e-4** | [Resources](cycle-4-resource-report.json); ranking sensitivity remains even for two passing maps. Study scoring uses float64 maps. |
| Actual worker | Four jobs complete; replay drift 0 across three compared hypotheses; zero target-query encodings | [Worker](cycle-4-worker-verification.json). Two concepts and four calibration examples, so this is integration validation. |
| Actual PLN runtime | Clean checkout reproduces initial truth values/posterior exactly | [PLN](cycle-4-pln.json), clean PeTTa `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`; authored graph and existing SWI-Prolog. |
| Offline API adapters | Mocked contract tests pass in the full suite | **No live calls or empirical provider quality validation.** |
| Final scoring completeness | 776 main methods / 114 paired comparisons; 19 auxiliary methods, nine WiC methods and 15 legacy methods | Publisher requires primary method-manifest equality, auxiliary lock/method/WiC equality and all 15 legacy scored methods. |
| Static validation and artifacts | Passed; 51 strict JSON/GZip files, 879 unique cell records and nine reviewed SVG/PNG figure pairs | Lint, compilation, whitespace, local document links and visual inspection. The complete result archive matches numeric scoring after replacing repeated spectra with references to the full fit manifest. |

The final validation-log commit changes only this record and its JSON test log;
the tested source is the publication revision above.

The 50 tests added since the frozen baseline cover exact representation identity,
local-only loading, tensor/pooling behavior, covariance/rectangular math, residual
translation rules, calibration separation and identity, posterior/unknown handling,
packet replay/dependencies/retractions, worker budgets and offline provider
contracts. These counts do not claim that every omitted experiment has a test.

Primary selection (`3e627b4`), high-width selection (`852e691`), auxiliary
calibration (`63394ba`) and primary calibration (`e13c3e3`) were committed before
initial final scoring. That first attempt is invalid because WSD source IDs
collided. The deterministic identity repair and regression guards were committed
at `6e7067e` before corrected rescoring. The [repair record](cycle-4-corpus-id-repair.json)
verifies unchanged non-final data, all 776 method identities and both calibration
input/artifact sets. No models or thresholds were reselected. The
[evaluation-start record](cycle-4-evaluation-start.json) identifies the corrected
run and both original lock IDs.

Fresh checkout checks reuse pinned local assets and an existing installed Python
environment. There is no clean dependency reinstall or independent-machine
reproduction claim. The worker's original empty-comparison fixture and expensive
pre-optimization timings are retained. The clean PLN rerun is distinguished from
the initially dirty installed runtime. Interrupted encoder work is retained as
partial cache data and excluded from completed-cell counts.
