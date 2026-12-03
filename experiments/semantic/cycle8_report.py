"""Render the final Cycle 8 narrative from frozen machine-readable outcomes."""

from pathlib import Path

import numpy as np

from .cycle8_data import read

NAMES = ("Qwen", "BGE", "Mixedbread")


def number(x, digits=4):
    return "unavailable" if x is None else f"{x:.{digits}f}"


def bounds(value, scale=1, suffix=""):
    intervals = [
        g["adjusted"]
        for g in value.get("groups", {}).values()
        if g.get("adjusted") is not None
    ]
    return (
        "unavailable"
        if not intervals
        else f"[{scale * min(v[0] for v in intervals):.4f}{suffix}, {scale * max(v[1] for v in intervals):.4f}{suffix}]"
    )


def run(root=".semantic/cycle-8"):
    root = Path(root)
    r, w, c, x, g, d, a, live = (
        read(name, root)
        for name in (
            "retrieval-results",
            "width-results",
            "calibration-results",
            "extraction-results",
            "relational-results",
            "dialogue-results",
            "active-results",
            "student-live-cost",
        )
    )
    cells = read("cell-results", root)
    resources = read("resource-report", root)
    validation = read("cycle-8-validation", "docs/semantic-perception")
    calibration_values = [
        v for method in c["methods"].values() for v in method.values()
    ]
    h1 = {
        kind: sum(v[kind]["gain_gate"] == "PASS" for v in r["directions"].values())
        for kind in ("frozen", "metric")
    }
    native = {
        kind: sum(v[kind]["native_gate"] == "PASS" for v in r["directions"].values())
        for kind in ("frozen", "metric")
    }
    primary = w["models"]["1"]["methods"]
    h3 = sum(
        primary[k]["gate"] == "PASS"
        for k in ("conditional", "fixed-256", "global", "random")
    )
    lines = [
        "# Cycle 8 results",
        "",
        f"On the fresh FEWS population, {h1['frozen']}/6 frozen treatments and {h1['metric']}/6 newly selected metric/map treatments pass the transfer-gain gate. {sum(v['h2_gate']=='PASS' for v in r['students'].values())}/3 students pass the combined teacher-quality/recall/direct-cost gate. {h3}/4 primary BGE width policies pass the combined quality/retrieval-cost gate. H4 remains unavailable because independent lexical and scope annotation is missing.",
        "",
        "All three passing BGE policies use the full 1,024 dimensions. Their cost-gate passes do not demonstrate adaptive resolution reduction: the timings compare different index/read paths at the same width. The 256-dimensional policy fails the combined gate.",
        "",
        "All features remain opt-in. The cycle creates no ontology entries automatically and changes no production defaults. Earlier reports remain intact. Fresh test populations differ from earlier cycles; these numbers are not a longitudinal improvement estimate.",
        "",
        "## Execution and evidence",
        "",
        f"The exact registry contains **{cells['planned']} planned records**, **{cells['executed']} executed**, with final statuses {cells['status_counts']}. Final failed cells: {cells['status_counts'].get('FAILED', 0)}; failed execution attempts: {resources['job_status_counts'].get('FAILED', 0)}. These include controls, contract tests and administrative checks. Failed execution attempts are preserved separately from cells that later completed successfully.",
        "",
        "The final lexical cohort has 1,399 mentions: 1,079 known, 240 controlled aliased unknown and 80 empty-alias inputs, spanning 1,028 expressions and 1,257 source proxies. It contains 76 ambiguous expressions, 157 multiword mentions and no independently labeled unresolved contexts. The 5,000/200/200/200 coverage targets were not met; exclusions and margins were not relaxed. Calibration/development contain only 124/123 mentions and two ambiguous expressions each. This small selection population limits confidence in generalization.",
        "",
        "Re-DocRED contributes 256 final documents with 6,613 annotated mentions and 8,724 relations; MultiWOZ contributes 500 final dialogues, 3,701 user turns, 254 nonempty state corrections and 47 deletions. Their existing human annotations support relation/coreference and task-slot diagnostics, respectively. Neither supplies the complete lexical/scope gold required for H4. No new independent human review was commissioned for this cycle. Pretraining exposure is unknown.",
        "",
        "The [leakage and annotation audit](cycle-8-leakage-annotation-audit.json) found no prohibited source/expression, exact/near context or auxiliary overlap. Source groups are normalized bibliographic proxies, not verified work identities. The [global selection](cycle-8-selection-lock.json), [calibration](cycle-8-calibration-lock.json) and [evidence locks](cycle-8-evidence-file-lock.json) were committed before releasing any final annotations.",
        "",
        "## Transfer and metric learning",
        "",
        "| Direction | Frozen ΔMRR [adjusted envelope] | Gain / native NI | Selected metric/map ΔMRR [adjusted envelope] | Gain / native NI |",
        "|---|---|---|---|---|",
    ]
    for direction, v in r["directions"].items():
        source, target = map(int, direction.split("-"))
        f, m = v["frozen"], v["metric"]
        lines.append(
            f"| {NAMES[source]} → {NAMES[target]} | {number(f['gain']['estimate'])} {bounds(f['gain'])} | {f['gain_gate']} / {f['native_gate']} | {number(m['gain']['estimate'])} {bounds(m['gain'])} | {m['gain_gate']} / {m['native_gate']} |"
        )
    lines += [
        "",
        f"Target-native noninferiority passes {native['frozen']}/6 frozen and {native['metric']}/6 newly selected treatments. Transfer gain requires at least .03 MRR and positive lower bounds under both document and expression grouping; native noninferiority uses −.05. Each six-direction family is adjusted separately. The table shows the envelope of the two adjusted intervals, and each point averages the three fixed seeds.",
        "",
        "The sole passing new treatment is Mixedbread → Qwen with a learned map and fixed identity metric. This pass does not establish an independent metric-learning benefit. Development selected metric-only treatments for the two Qwen-source directions and map-only treatments for the other four directions; none of the new selected treatments establishes target-native noninferiority.",
        "",
        "The 144 new metric cells distinguish fixed-map learned metrics, learned maps with identity metric, joint optimization, Householder controls and matched native controls. All use the same training-only labels/hard negatives and 60-step cap. The full PSD family is a bounded neighborhood of identity. Parameter counts, convergence, spectrum bounds, norm/score distributions, hubness, rank/condition diagnostics and map–metric interactions are in the [registry](cycle-8-metric-registry.json), [full final metrics](cycle-8-final-method-metrics.json), [numerical audit](cycle-8-numerical-checks.json) and [metric/distillation results](cycle-8-metric-distillation-results.json). Missing exact Qwen 50k seed populations remain 144 unavailable records.",
        "",
        "![Transfer uncertainty](cycle-8-transfer-uncertainty.png)",
        "",
        "## Complementary retrieval distillation",
        "",
        "| Query encoder / selected student | Global MRR | Recall@20 | Teacher ΔMRR [adjusted envelope] | Direct total query saving | Combined H2 |",
        "|---|---:|---:|---|---:|---|",
    ]
    for model, v in r["students"].items():
        m = int(model)
        cost = live["methods"][f"student-{m}"]
        lines.append(
            f"| {NAMES[m]} / {v['selected']['kind']} | {number(np.mean([s['global_mrr'] for s in v['metrics']]))} | {number(v['recall20']['value'])} | {number(v['teacher_noninferiority']['estimate'])} {bounds(v['teacher_noninferiority'])} | {100*cost['saving']:.2f}% {bounds(cost['paired_cost_saving'], 100, '%')} | {v['h2_gate']} |"
        )
    lines += [
        "",
        f"The three-encoder teacher has MRR {number(r['teacher']['global_mrr'])}. Its training-only standardized score fusion is a ranking target, not calibrated truth. The 81 student cells include analytical projections, full-inventory KL, sampled listwise, pairwise and supervised objectives. Sampled KL has no importance correction and is not full-inventory KL. One student query uses one native encoder and its adapter; teacher prototypes and any projection are prepared offline. Teacher queries are never invoked inside student inference.",
        "",
        f"Across {len(r['retrieval_recall_gates'])} selected seed-0 method checks, {sum(v['global_gate']=='PASS' for v in r['retrieval_recall_gates'].values())} pass the global Recall@20 lower-bound gate and {sum(v['lexical_gate']=='PASS' for v in r['retrieval_recall_gates'].values())} pass the alias-assisted lexical Recall@10 lower-bound gate. These use the full known-query cohort, including unambiguous aliases; they do not establish calibrated grounding.",
        "",
        "The latency experiment measures 32 fixed development queries, three randomized repetitions, new native forwards and exact retrieval, with all three encoders resident. Startup and offline index work are separate. Cost intervals bootstrap the same ratio of summed times as the point estimate; both savings and their intervals are percentages. These are warm shared-host measurements. H2 additionally requires Recall@20 lower bound .95, both teacher-MRR lower bounds −.05 and direct savings/lower bounds at least 25%. A native improvement alone does not pass H2.",
        "",
        "The [detailed results](cycle-8-metric-distillation-results.json) retain matched supervised native comparisons, two-native controls, teacher top-20 overlap, complementary rescues and held-out positive-query concept/expression strata. Prototype/negative exposure is reported separately: unseen positive query concepts do not imply unseen definitions. The [encoder router](cycle-8-encoder-router-results.json) chooses before one query encoder using contextual metadata and a development nominal budget. Its measured actual budget and one-percent parity checks are reported separately; nominal equality is not claimed as actual equality.",
        "",
        "![Student quality and cost](cycle-8-student-quality-cost.png)",
        "",
        "## Adaptive width and index performance",
        "",
        "| Primary BGE policy | Mean width | ΔMRR [adjusted envelope] | Δmacro [adjusted envelope] | Measured retrieval/transform saving | Modeled encoder-inclusive saving | H3 |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for name in ("conditional", "fixed-256", "global", "random"):
        v = primary[name]
        lines.append(
            f"| {name} | {v['mean_width']:.2f} | {number(v['mrr_comparison']['estimate'])} {bounds(v['mrr_comparison'])} | {number(v['macro_comparison']['estimate'])} {bounds(v['macro_comparison'])} | {100*v['cost']['saving']:.2f}% | {100*v['end_to_end']['estimated_total_saving']:.2f}% | {v['gate']} |"
        )
    lines += [
        "",
        "Both quality lower bounds must exceed −.01 and measured retrieval/transform savings and their lower bounds must reach 25%. Full encoder cost is always charged; no early exit saving is claimed. Encoder-inclusive values sum separately measured components and are not direct single-query latency. The primary comparison uses the frozen Cycle 7 BGE PSD geometry and an optimized unrotated full-native reference. Router decision/transform/read work is charged cumulatively. Fixed/global/random actual cost parity is explicitly checked.",
        "",
        "The conditional, global and random policies all retain 1,024 dimensions and reproduce native quality. Their 27–29% observed retrieval/transform savings compare cumulative chunked index reads with a single contiguous native-index read. This experiment does not isolate the cause of that timing difference or establish savings from lower resolution. A matched full-width chunked-native control is needed before attributing these passes to adaptive width. This interpretation leaves the locked numerical gate outcomes unchanged.",
        "",
        "The [resident benchmark](cycle-8-resident-index-benchmarks.json) completed 180 cells across real inventories of 5,899, 13,151 and 27,025 concepts, resident/file-backed storage, batch 1/16, five widths and three seeds. It reports first-read and warm p50/p95/p99, throughput, index/build bytes and sampled RSS. Batch-16 latency is elapsed batch cost divided by 16, not request-level waiting latency. There is no OS cache eviction or physical DRAM-traffic claim. The [width report](cycle-8-width-results.json) includes a separate 65-comparison prefix family; 30 unsupported BGE/Mixedbread MRL cells remain unavailable. The [pre-final power plan](cycle-8-power-plan.json) is a simulation under declared assumptions, not proof of achieved power.",
        "",
        "![Width quality and cost](cycle-8-width-quality-cost.png)",
        "",
        "## Constrained observations and relational inference",
        "",
        "| Final Re-DocRED arm | Valid outputs | Occurrence coverage | Relation precision | Recall | F1 | Total observed seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (
        "conservative",
        "parser",
        "coref",
        "unconstrained",
        "constrained",
        "gold",
    ):
        v = x["cells"][arm + "/final"]
        lines.append(
            f"| {arm} | {v['counts']['valid']}/{v['counts']['documents']} | {number(v['occurrence_coverage'])} | {number(v['relation_precision'])} | {number(v['relation_recall'])} | {number(v['relation_f1'])} | {v['seconds']:.2f} |"
        )
    lines += [
        "",
        "Finite classification enumerates only fixed source occurrence IDs and eight training-selected Wikidata predicates plus NONE. It is an actual finite output constraint; the unconstrained generation control uses post-hoc validation. Automatic occurrence/pair caps are 16/8 and source-derived, never gold-derived. Over-limit or malformed inputs abstain without truncation/repair. Scope fields stay UNKNOWN and proposals are not asserted world facts. Structural validity is distinct from semantic accuracy; absent annotation is not proof of a false world claim. The coreference arm emits links only, and the gold arm is an oracle.",
        "",
        "NONE labels mean no registered predicate for the capped pair; the fixed scorer's broader no-supported-relation hypothesis can mismatch unregistered relations. This limitation was documented before final labels, without changing the scorer mid-run. Rejected occurrence/predicate/scope packets and unindexed coreference spans are counted separately. Auxiliary duplicate checks cover whole documents/dialogues; common short turns may recur.",
        "",
        f"The 24 graph/PLN records are completed relation-classification diagnostics. Full H4 status is **{g['h4_gate']}**. Inverse-pair components have two variables and 81 exact assignments; they do not establish broad natural lexical graph quality. Supported-edge admission requires 200 independently informative documents. Per-cell admission, edge counts, exact/BP errors, proper scores and document-bootstrap known-relation macro differences are in the [graph/PLN report](cycle-8-graph-pln-results.json). Neutral missing factors remain neutral, and zero selected weight is allowed.",
        "",
        "Development selected factor weight zero for both automatic and gold observations. Every final diagnostic therefore has zero nonneutral factors and fails informative-cohort admission. No natural propagation utility test is established by these executed diagnostics.",
        "",
        "Actual pinned PLN deduction consumes bounded pairwise support, with strength and confidence separately calibrated before candidate normalization. It is not a full joint PLN graph solver. Automatic and oracle observations are separate; calibration uses calibration data and factor weights use development. Failed inputs count as errors with explicit proper-score penalties. Authored cycles, repeated/independent/conflicting support, withdrawal and retained-state/rebuild checks are mechanics diagnostics, not independent natural semantic gold.",
        "",
        "![Extraction validity and quality](cycle-8-extraction-validity-quality.png)",
        "",
        "## Calibration and episodic evidence",
        "",
        f"Across {len(calibration_values)} method/calibrator combinations, **{sum(v['unknown_gate']=='PASS' for v in calibration_values)} pass unknown detection** and **{sum(v['grounding_gate']=='PASS' for v in calibration_values)} pass grounding**. Zero accepted outputs cannot pass. Controlled hash-withheld senses are missing-inventory unknowns, not unresolved ambiguity or natural prevalence. All selected methods preserve multi-gold probability mass. [Calibration results](cycle-8-calibration-results.json) include NLL, Brier, reliability, ECE, risk–coverage, aliased AUROC/AUPRC, accepted unknowns and frozen-threshold prior-shift reweighting. The disagreement calibrator incurs extra encoders and is not included in the one-encoder H2 cost claim.",
        "",
        "| Dialogue correction comparison | Δaccuracy | Adjusted interval | Gate |",
        "|---|---:|---|---|",
    ]
    for name, v in d["comparisons"].items():
        lines.append(
            f"| {name} versus {v['baseline']} | {number(v['estimate'])} | [{number(v['adjusted'][0])}, {number(v['adjusted'][1])}] | {v['gate']} |"
        )
    lines += [
        "",
        "All 254 nonempty correction events are scored; disjoint replacements and overlapping acceptable-value changes are descriptive subgroups. The full 500-dialogue cohort is evaluated, with actual incremental ledger mechanics on a fixed 64-dialogue subset and equivalent state replay elsewhere. Oracle noncategorical spans are not delivery of the full gold state. Deletions and right-censored recovery are separate in the [dialogue metrics](cycle-8-dialogue-metrics.json).",
        "",
        "| Conditional episodic policy versus | Quality difference | Actual cost ratio | Risk-increase upper bound | Combined quality/cost gate |",
        "|---|---:|---:|---:|---|",
    ]
    for name, v in a["comparisons"].items():
        lines.append(
            f"| {name} | {number(v['quality']['estimate'])} | {number(v['actual_cost_ratio'])} | {number(v['selective_risk']['conservative_increase_upper'])} | {v['gate']} |"
        )
    lines += [
        "",
        "The episodic experiment dispatches versioned SQLite task-slot snapshots using only current/past turns. Conditional prediction is timed; contextual features are precomputed for every policy, and original extraction/offline snapshot construction are separate. Fixed/random controls use the frozen development action fraction, with actual one-percent cost parity reported. This does not claim an implemented unified neural anytime controller, real clarification responses, or independent lexical/scope correction. [Active results](cycle-8-active-results.json) retain all six policies and denominators.",
        "",
        "## Persistence, numerical checks and validation",
        "",
        "The opt-in backend-neutral memory separates stable symbolic identity from versioned metadata, immutable native vectors, replaceable derived views and untrusted hypotheses. The SQLite backend uses atomic compare-and-swap updates and replayable events. Tests cover upgrades/stale transforms, rollback, concurrent reads/writes, missing views and restart. The [demonstration](cycle-8-multi-view-contracts.json) explicitly imports 32 existing dictionary IDs, stores 96 native and 32 derived views, and preserves IDs across restart and native/transferred retrieval without claiming geometric equivalence.",
        "",
        f"The final source checkout passes **{validation['final_source_tests']['passed']} tests** in {validation['final_source_tests']['seconds']:.2f}s at `{validation['final_source_tests']['receipt']['revision']}`. Nine selected metric fits, three selected students and twelve frozen baseline fits reproduce exactly; all three corpus reconstructions match their hashes. Reused weights, dependencies, source archives and training vectors are explicit. Fresh cache-disabled forwards and actual worker/channel integration are separate checks in the [validation receipt](cycle-8-validation.json).",
        "",
        "FP64 is the primary scoring reference. All 25 strict FP32 full-ranking checks fail, despite identical top decisions and maximum posterior difference below 5.1e-8. Existing tolerances are unchanged; these diagnostic failures are not concealed by decision agreement. The original channel response remains unchanged and semantic context remains untrusted. Actual cancellation, restart, replay, withdrawal and pinned PLN checks are documented, with their tested revisions and scopes.",
        "",
        "## Resources and limitations",
        "",
        f"Peak sampled aggregate RSS was {resources['samples']['peak_aggregate_rss_bytes']/1024**3:.2f} GiB and peak new artifacts {resources['samples']['peak_new_artifact_bytes']/1024**3:.2f} GiB. Minimum observed free space was {resources['samples']['minimum_free_bytes']/1024**3:.2f} GiB. Recorded maximum sample gap was {resources['samples']['maximum_sample_gap_seconds']:.3f}s. API and paid GPU spend were $0; local CPU cost was unmetered. The [resource report](cycle-8-resource-report.json) gives absolute windows, every receipt, reused dependency versions and observed limits.",
        "",
        "One outer pilot supervisor terminated with exit 143; its cause is unknown. The child stopped on a stale lease. The unobserved gap is not claimed as continuously verified resource compliance. The failed attempt and partial outputs remain, as do the failed initial width-selection path and orchestration error; explicit retries are distinguished from research failures in the [failure census](cycle-8-failure-census.json).",
        "",
        "Final relation evaluation encountered an output-serialization failure after twelve diagnostic cells: a NumPy boolean adequacy flag could not be written to JSON. Its retry completed all 24 graph diagnostics, then extraction reporting stopped when a successful record's null error was treated as text. Both failed receipts and logs are preserved, along with the first partial report. Repairs change only report output handling; validated PLN caches and all locked evidence, selections and gates remain unchanged. A separate attempt resumes only the extraction summary. The final fresh-checkout suite includes regressions for both report boundaries.",
        "",
        "Independent 4096D fitting did not run. The complete prior 1k forecast is 30,332.98 seconds; the separate 14-hour CPU proposal includes a safety factor and reserve. The Qwen BF16 padding failure remains failed at the original .001 tolerance. Atomic shard/resume tests use small arrays and do not count as a 4096D fit. Larger widths are deferred and paid compute unauthorized. See the [high-width plan](cycle-8-highwidth-admission-resume.json).",
        "",
        "## Next decision",
        "",
        "Keep experimental defaults disabled and prioritize a larger independently annotated, source-disjoint calibration/context cohort before more ontology-discovery features. Use the transfer, student and width gates to choose narrowly targeted follow-up experiments rather than treating point gains or schema validity as grounding. The relation arm needs independently labeled lexical links and scope; the calibration arm needs substantially more ambiguous development/calibration examples. Authorize a separate high-width tier only after the padding contract and complete-run forecast are resolved.",
        "",
        "Reproduction commands, exact source identities and publication checks are in the [reproduction guide](cycle-8-reproduction.md). The [package matrix](cycle-8-package-matrix.md) and [artifact manifest](cycle-8-artifact-manifest.json) provide the complete accounting.",
    ]
    (Path("docs/semantic-perception") / "cycle-8-results.md").write_text(
        "\n".join(lines) + "\n"
    )
    labels = {
        "WP02": "Fresh frozen transfer; missing exact training seeds retained",
        "WP03": "144 matched metric/map/native treatments",
        "WP04": "81 students and six retrieval controls",
        "WP05": "Persistent multi-view contracts and explicit existing-ID import",
        "WP06": "Nested readouts and routers; unsupported MRL unavailable",
        "WP07": "180 resident/file-backed index measurements",
        "WP08": "Identical-input extraction; validity and relation quality separate",
        "WP09": "Independent annotation coverage; scope/unresolved/review unavailable",
        "WP10/11": "Bounded relation/actual-PLN diagnostics; full H4 unavailable",
        "WP12": "Four calibration families across 25 selected methods",
        "WP13": "Nine dialogue arms and six episodic policies",
        "WP14": "Separate high-width plan; no new 8B fitting",
        "WP01/15": "Baseline, audits, fresh verification and publication package",
    }
    matrix = [
        "# Cycle 8 package matrix",
        "",
        f"{cells['planned']} planned records; {cells['executed']} executed. Final statuses: {cells['status_counts']}. Final failed cells: {cells['status_counts'].get('FAILED', 0)}; failed attempts: {resources['job_status_counts'].get('FAILED', 0)}. Attempt failures and research gates are separate dimensions.",
        "",
        "| Package | Completed | Failed | Unavailable | Resource blocked | Unauthorized | Deferred | Scope |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for package, counts in cells["package_counts"].items():
        matrix.append(
            "| "
            + package
            + " | "
            + " | ".join(
                str(counts.get(k, 0))
                for k in (
                    "COMPLETED",
                    "FAILED",
                    "UNAVAILABLE",
                    "RESOURCE_BLOCKED",
                    "UNAUTHORIZED",
                    "DEFERRED",
                )
            )
            + " | "
            + labels[package]
            + " |"
        )
    matrix += [
        "",
        "A completed diagnostic is not a passed research hypothesis. H4 cannot pass without independent lexical/scope gold even when its 24 diagnostic cells execute. Available lexical annotation falls short of target coverage. Missing Qwen 50k seeds and ineligible token-state MRL contracts remain unavailable, never approximated with partial populations.",
        "",
        "The exact per-cell identities, seeds, evidence links, statuses and omissions are in [cycle-8-planned-cells.json](cycle-8-planned-cells.json); the original [preregistration registry](cycle-8-planned-cells-preregistered.json) is preserved. See [results](cycle-8-results.md), [failure census](cycle-8-failure-census.json), [validation](cycle-8-validation.json) and [reproduction](cycle-8-reproduction.md).",
        "",
        "Publication status in the cell registry means the local reviewed artifact package. The final remote Git/GitHub SHA agreement is verified after committing and reported separately; it is not a self-referential hash inside the commit.",
    ]
    (Path("docs/semantic-perception") / "cycle-8-package-matrix.md").write_text(
        "\n".join(matrix) + "\n"
    )


if __name__ == "__main__":
    run()
