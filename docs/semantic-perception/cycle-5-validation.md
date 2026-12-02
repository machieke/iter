# Cycle 5 validation

The bounded cycle completed with **173 passing tests**, **74/90 primary fits**, **134 total full-width fits**, and **8 compression fits**. Verification establishes implementation and cached reproducibility; it does not change the failed or missing research gates.

| Check | Result and scope |
|---|---|
| Frozen baseline | 133 tests passed at `84d73bacec7b3dff5584234b49eefdfb165ae321`; selected Cycle 4 maps reproduced. |
| Full suite, clean checkout | 173 passed in 108.37 s at `c87183cf68281e907c2958098fd7af79aa9b94da`. Only publisher reporting changed afterward; production code, scientific rules and tests are identical. |
| Fresh corpus reconstruction | Rows, inventory, compressed manifest, sealed labels and conflict-file hashes matched exactly at `0b09761384d23f76ebac8edbcb0d0cae5441bce2`. |
| Fresh selected-fit reproduction | Six 50k seed-0 maps reproduced with maximum error **0**, tolerance 1e-8. |
| Full-width artifact audit | All 134 map checksums, finite values, dimensions, training IDs, space contracts and zero target-query encoding declarations verified; 2375 completed cache shards verified. |
| Final scoring completeness | All 134 full-width maps scored with matching fit hashes; all 12 transferred-experience cells completed. |
| Compression | Eight checksummed, finite, dimension-checked maps scored; no independent compression refit claimed. |
| Actual PLN and persistent worker | Fresh retained-state and combined worker reruns passed: 32 inference cycles, 16 worker updates, four restarts, zero rebuild/restart drift. Authored calibration remains distinct from natural truth calibration. |
| Static artifacts | 81 strict JSON/GZip files parsed; 63 relative links resolved; three SVGs parsed and visually reviewed. Ruff and whitespace checks passed. |
| Preservation | Earlier cycle artifacts, invalid attempts and repair receipts retained; two WSD locks and eight critical scientific rule files unchanged from the committed final lock. |

The checks reused installed dependencies, pinned local assets and verified vector caches. No clean dependency installation, independent machine or full independent re-encoding is claimed. The [fresh reproduction](cycle-5-fresh-reproduction.json), [test receipt](cycle-5-fresh-tests.json), [compression audit](cycle-5-compression-validation.json), and [machine-readable validation](cycle-5-validation.json) record the exact scope.

The first staged publication check detected Matplotlib SVG trailing whitespace after an earlier unstaged-only check had passed. A formatting-only follow-up removed it, verified equivalent XML content, and repeated whitespace validation across the complete implementation, tests and research-artifact diff from baseline. The original user brief retains its three intentional Markdown hard-break lines. The local publication commit was retained; history was not rewritten. This export repair is included in the [repair census](cycle-5-repair-census.json).

Sixteen primary repeats remain resource-blocked, alongside high-width paired maps and MRL. The final corpus has 27 ambiguous expressions and no multiword or genuinely unresolved final mentions. Natural scope annotation, new human double annotation, and a matched automatic/gold no-reasoning/relational/PLN quality comparison remain absent. The resource sampler has a disclosed 34.1-minute gap; its unobserved peak is unknown. The primary stop used measured throughput and fixed extraction order, with partial caches retained.

API spend was **$0**; local compute, storage and bandwidth costs are unmetered. Defaults, ontology promotion, reliability routing and autonomous grounding remain off. The final commit SHA and fork/API agreement are verified after committing this report, and are given in the completion response. See [results](cycle-5-results.md), [package matrix](cycle-5-package-matrix.md), and [reproduction](cycle-5-reproduction.md).
