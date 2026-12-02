"""Publish completed Cycle 5 receipts, numeric reports, figures and honest cell census."""

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save
from .cycle4_extract import specs


def run(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(exist_ok=True, parents=True)

    def read(name, default=None):
        path = root / (name + ".json")
        return json.loads(path.read_text()) if path.exists() else default

    def public(name, value):
        save(destination / ("cycle-5-" + name + ".json"), value)

    native = {m: read(f"native-results-{m}") for m in range(3)}
    experience = {m: read(f"prototype-results-{m}") for m in range(3)}
    if not all(native.values()) or not all(experience.values()):
        raise ValueError(
            "Complete locked primary native and experience evaluations before publication"
        )
    selection = read("selection-lock")
    registry = read("fit-registry", {})
    transfers = read("transfer-results", {})
    controls = read("control-results", {})
    visibility = {m: read(f"visibility-{m}", {"views": {}}) for m in range(5)}
    natural = read("natural-dialogue-results")
    corpus = read("corpus-summary")
    copied = [
        "ledger-performance",
        "fit-registry",
        "fit-cells",
        "compression-fits",
        "transfer-results",
        "experiential-transfer-results",
        "factorial-results",
        "control-results",
        "residual-results",
        "journal-performance",
        "numerical-performance",
        "pln-worker-results",
        "natural-dialogue-results",
        "development-scheduler",
        "highwidth-4096-schedule",
        "highwidth-4096-exit",
        "highwidth-stop-forecast",
        "primary-stop-forecast",
        "final-fit",
        "final-scoring-refresh",
        "deadline-enforcement",
        "resource-monitor-repair",
        "fresh-tests",
        "fresh-reproduction",
        "fresh-pln-worker",
        "fresh-pln",
        "final-evaluation-start",
        "final-evaluation-run",
        "final-score-hashes-before-serialization-repair",
    ]
    for model in range(3):
        copied += [
            f"native-results-{model}",
            f"prototype-results-{model}",
            f"prototype-lock-{model}",
            f"prototype-provenance-{model}",
            f"latency-{model}",
        ]
    for name in copied:
        if (root / (name + ".json")).exists():
            shutil.copyfile(
                root / (name + ".json"), destination / ("cycle-5-" + name + ".json")
            )
    public(
        "context-visibility-audit",
        dict(
            models=visibility,
            diagnostic_only=True,
            ineligible_views_retained=True,
            caveats=[
                "Controlled authored development screening; selected views still require fresh sense and calibration gates",
                "Competing-clue contexts have no forced gold label",
                "BGE native extension was adaptive before natural development selection",
                "Multiword/Unicode/padding checks are structural fixtures; fresh MASC final contains no multiword mentions",
            ],
        ),
    )
    models = {}
    for i, spec in enumerate(specs()):
        path = (
            root / "models" / str(i) / "asset-lock.json"
            if i == 4
            else Path(".semantic/cycle-4/models") / str(i) / "asset-lock.json"
        )
        models[str(i)] = dict(
            spec=spec,
            verified_asset_lock=json.loads(path.read_text()) if path.exists() else None,
            selected=selection["models"].get(str(i), {}).get("selected"),
            related_family="Qwen" if i in (0, 3, 4) else spec["model_id"],
            documented_mrl_applies_to="Documented trained final output only; no arbitrary hidden-state truncation"
            if spec["mrl"]
            else None,
        )
    public(
        "model-inventory",
        dict(
            models=models,
            frozen_768_controls="Cycle 4 regression receipts only; no fresh 768D confirmatory extraction",
            additional_local="E5/Jina/Voyage deferred under local resource and verified-adapter constraints",
            commercial="UNAUTHORIZED; no live API requests or data transmission",
        ),
    )
    public(
        "prototype-audit",
        {
            str(m): dict(
                inventory=native[m]["prototype_audits"],
                selected_experience=experience[m]["selected"],
                budgets={b: x["audit"] for b, x in experience[m]["budgets"].items()},
            )
            for m in range(3)
        },
    )
    public(
        "calibration-audit",
        {
            str(m): dict(
                selected_policy=native[m]["selected_unknown_policy"],
                policies=native[m]["calibration"],
                proper_scores=native[m]["probability_quality"],
                risk_coverage=native[m]["risk_coverage"],
                equal_stratum_unknown_rate=native[m]["equal_stratum_unknown_rate"],
            )
            for m in range(3)
        },
    )
    public(
        "leakage-audit",
        dict(
            rows_sha256=corpus["rows_sha256"],
            manifest_hash=corpus["manifest_hash"],
            inventory_hash=corpus["inventory_hash"],
            sealed_label_hash=corpus["sealed_label_hash"],
            exclusions=corpus["exclusions"],
            coverage=corpus["coverage"],
            source_conflicts="cycle-5-source-conflicts.json",
            exact_label_coverage_asserted=True,
            deduplication="Normalized exact context plus five-shingle Jaccard >=.8 against all prior C3/C4 contexts and within fresh contexts before capped splits",
            source_group_rule=corpus["source_group_rule"],
            wordnet_mapping=corpus["wordnet_mapping"],
            evaluation_used_for_selection=False,
            known_limitations=[
                "Source parent-directory groups are not proven independent authors or domains",
                "Public model pretraining overlap cannot be ruled out",
                "Only 27 final ambiguous expressions and no multiword final mentions",
                "No genuinely unresolved final contexts survived the fixed selection; subgroup inconclusive",
            ],
        ),
    )
    samples = [json.loads(line) for line in (root / "resource-samples.jsonl").open()]
    resource = dict(
        primary_tier=read("primary-tier"),
        highwidth_tier=read("highwidth-tier"),
        first_sample=samples[0]["utc"],
        last_sample=samples[-1]["utc"],
        samples=len(samples),
        peak_sampled_rss_gib=max(s["rss_kib"] for s in samples) / 1024**2,
        peak_artifact_physical_gib=max(s["artifact_physical_bytes"] for s in samples)
        / 1024**3,
        minimum_free_disk_gib=min(s["free_bytes"] for s in samples) / 1024**3,
        stops=read("deadline-enforcement", {}).get("stops", []),
        primary_forecast_stop=read("primary-stop-forecast"),
        highwidth_forecast_stop=read("highwidth-stop-forecast"),
        api_spend_usd=0,
        gpu_provisioning=False,
        unmetered_costs="Local CPU, disk, electricity and network bandwidth; no monetary total assigned",
        sampling_seconds=20,
        sampling_gap=read("resource-monitor-repair"),
        disk_measurement_retries=sum(
            s.get("disk_measurement_attempts", 1) - 1 for s in samples
        ),
        scope="Sampled Cycle 5 module process RSS; discovered descendants included from 22:25 UTC. RSS may double-count shared pages. Not a strict instantaneous peak or complete CPU-time meter.",
        inference_precision="FP32 CPU; FP64 fitting/scoring; no quantization",
        timing_contention="Concurrent local experiments; no isolated machine throughput claim",
        resources_within_sampled_ceiling=max(s["rss_kib"] for s in samples) * 1024
        <= 48 * 1024**3
        and max(s["artifact_physical_bytes"] for s in samples) <= 60 * 1024**3
        and min(s["free_bytes"] for s in samples) >= 25 * 1024**3,
    )
    public("resources", resource)
    gate_rows = []
    for m in range(3):
        policy = native[m]["calibration"][native[m]["selected_unknown_policy"]]
        gate_rows += [
            dict(
                gate="context_visibility",
                model=m,
                status="PASS"
                if visibility[m]["views"][selection["models"][str(m)]["selected"]][
                    "eligible"
                ]
                else "FAIL",
            ),
            dict(gate="sense_discrimination", model=m, status=native[m]["sense_gate"]),
            dict(gate="matched_experience", model=m, status=experience[m]["gate"]),
            dict(
                gate="aliased_unknown", model=m, status=policy["aliased_unknown_gate"]
            ),
            dict(
                gate="known_grounding", model=m, status=policy["known_grounding_gate"]
            ),
        ]
    for a in range(3):
        for b in range(3):
            if a != b:
                cell = transfers.get(f"primary-{a}-{b}-50000-0")
                gate_rows.append(
                    dict(
                        gate="transfer_50k",
                        source=a,
                        target=b,
                        status=cell["noninferiority"] if cell else "BLOCKED_RESOURCE",
                    )
                )
    gate_rows += [
        dict(gate="natural_correction", status=natural["gate"]),
        dict(
            gate="replay",
            status="PASS"
            if natural["max_replay_restart_drift"] <= 1e-10
            and read("pln-worker-results")["max_restart_drift"] <= 1e-10
            else "FAIL",
        ),
        dict(gate="pln", status=read("pln-results")["status"]),
        dict(
            gate="engineering",
            status="PASS"
            if read("fresh-tests", {}).get("exit_code") == 0
            and read("fresh-tests", {}).get("clean_checkout") is True
            and read("fresh-reproduction", {}).get("status") == "PASS"
            and read("fresh-reproduction", {}).get("source_tree_clean") is True
            else "BLOCKED",
        ),
    ]
    primary_count = sum(k.startswith("primary-") for k in registry)
    numeric = dict(
        gates=gate_rows,
        completed_primary_fits=primary_count,
        planned_primary_fits=90,
        total_full_width_maps=len(registry),
        compression_maps=len(read("compression-fits", {})),
        native=native,
        experience_primary={
            m: {k: v for k, v in x.items() if k != "budgets"}
            for m, x in experience.items()
        },
        automatic_grounding_enabled=False,
        ontology_discovery_expanded=False,
    )
    public("numeric-results", numeric)
    cells = json.loads((destination / "cycle-5-planned-cells.json").read_text())[
        "cells"
    ]
    xp_transfer = read("experiential-transfer-results", {})
    for cell in cells:
        identifier = cell["id"]
        status, reason = "DEFERRED", "No executed artifact; not counted as evidence"
        fit_name = identifier
        if identifier.startswith("control-"):
            _, method, a, b = identifier.split("-")
            fit_name = f"control-{a}-{b}-{method}"
        if fit_name in registry:
            status, reason = (
                "COMPLETED" if fit_name in transfers else "BLOCKED",
                "Exact fit and scored holdout"
                if fit_name in transfers
                else "Exact fit; evaluation missing",
            )
        elif (
            identifier.startswith(("primary-", "control-", "factorial-"))
            and identifier != "factorial-asymmetry"
        ):
            status, reason = (
                "BLOCKED_RESOURCE",
                "Exact paired size/seed not completed within unchanged inference tier",
            )
        elif identifier.startswith("visibility-"):
            _, m, mode = identifier.split("-", 2)
            item = visibility[int(m)]["views"].get(mode, {})
            if item.get("status") == "COMPLETED":
                status, reason = (
                    "COMPLETED" if item.get("eligible") else "FAILED",
                    "Eligibility passed"
                    if item.get("eligible")
                    else "Controlled eligibility failed; retained diagnostic",
                )
            else:
                status, reason = "BLOCKED", item.get("reason", "View not executed")
                if identifier == "visibility-4-marked-context" and read(
                    "highwidth-stop-forecast"
                ):
                    status, reason = (
                        "BLOCKED_RESOURCE",
                        read("highwidth-stop-forecast")["marked_status"],
                    )
        elif identifier.startswith("prototype-"):
            _, m, tail = identifier.split("-", 2)
            method, budget = tail.rsplit("-", 1)
            if method in experience[int(m)]["budgets"][budget]["methods"]:
                status, reason = (
                    "COMPLETED",
                    "Identical inventory; per-sense label cap and matched controls reported",
                )
        elif identifier.startswith("calibration-"):
            _, m, policy = identifier.split("-", 2)
            if policy in native[int(m)]["calibration"]:
                status, reason = (
                    "COMPLETED",
                    "Locked thresholds; separate quality gates in numeric results",
                )
        elif identifier.startswith("experience-transfer-"):
            name = identifier.replace("experience-transfer-", "primary-") + "-0"
            item = xp_transfer.get(name, {})
            status, reason = (
                item.get("status", "BLOCKED_RESOURCE"),
                item.get(
                    "reason", "Fixed target experience, zero target query encodings"
                ),
            )
        elif identifier.startswith("high-"):
            status, reason = (
                "BLOCKED",
                "No eligible completed high-width paired corpus; exact requested size not substituted",
            )
        elif identifier.startswith("compression-"):
            completed = identifier.removeprefix("compression-") in controls.get(
                "compression", {}
            )
            status, reason = (
                "COMPLETED" if completed else "BLOCKED",
                "Training-only representative projection and final scoring"
                if completed
                else "Final projection scoring absent",
            )
        elif identifier.startswith(("ledger-", "journal-")):
            status, reason = (
                "COMPLETED",
                "Measured requested packet count; persistence remains history-dependent",
            )
        elif identifier.startswith("api-"):
            status, reason = "UNAUTHORIZED", "No live calls, credentials or uploads"
        elif identifier in {
            "natural-dialogue",
            "pln-rebuild",
            "actual-worker",
            "pln-worker-snapshot",
            "numerical-precision",
            "inference-latency",
            "score-fusion",
        }:
            status, reason = (
                "COMPLETED",
                "Scope and limitations in corresponding report",
            )
        elif identifier in {"factorial-asymmetry", "affine-paths"}:
            evidence = (
                read("factorial-results", {})
                if identifier == "factorial-asymmetry"
                else controls.get("paths", {})
            )
            completed = len(evidence) == 6 and all(
                r.get("status", "COMPLETED") == "COMPLETED" for r in evidence.values()
            )
            status, reason = (
                ("COMPLETED", "Full paired diagnostic recorded")
                if completed
                else ("BLOCKED_RESOURCE", "Exact path/factorial maps incomplete")
            )
        elif identifier == "residual-displacement":
            residual = read("residual-results", {}).get("results", {})
            completed = len(residual) == 6 and all(
                r.get("status") == "COMPLETED" for r in residual.values()
            )
            status, reason = (
                "COMPLETED" if completed else "BLOCKED_RESOURCE",
                "Authored development reuse only; fresh WSD residual test DEFERRED"
                if completed
                else "One or more exact paired residual maps unavailable",
            )
        elif identifier == "highwidth-mrl":
            status, reason = (
                "BLOCKED",
                "No eligible high-width paired corpus for matched MRL comparison",
            )
        elif identifier in {"fresh-tests", "fresh-reproduction"}:
            passed = (
                read(identifier, {}).get("exit_code") == 0
                if identifier == "fresh-tests"
                else read(identifier, {}).get("status") == "PASS"
            )
            status, reason = (
                ("COMPLETED", "Fresh checkout with declared cached dependencies/assets")
                if passed
                else ("BLOCKED", "Receipt absent or failed")
            )
        cell.update(status=status, reason=reason)
    public(
        "cell-registry",
        dict(
            cells=cells,
            status_counts=dict(Counter(c["status"] for c in cells)),
            warning="Completed execution is not a passed research gate; families and exact sizes remain distinct",
        ),
    )
    make_documents(
        destination, numeric, selection, transfers, natural, corpus, resource, read
    )
    figures(destination, native, transfers, read("ledger-performance"))


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def make_documents(out, numeric, selection, transfers, natural, corpus, resource, read):
    ledger = read("ledger-performance")["sizes"]["16384"]
    journal = read("journal-performance")["sizes"]["16384"]
    qwen_audit = numeric["native"][0]["prototype_audits"]
    factorial = read("factorial-results", {})
    factorial_summary = ""
    effects = [
        ("0-1", "source_at_new_inventory"),
        ("0-2", "source_at_new_inventory"),
        ("1-0", "inventory_at_new_source"),
        ("2-0", "inventory_at_new_source"),
    ]
    if all(
        effect in factorial.get(direction, {}).get("comparisons", {})
        for direction, effect in effects
    ):
        changes = [
            factorial[d]["comparisons"][e]["mrr"]["estimate"] for d, e in effects
        ]
        factorial_summary = (
            "At the fixed 5k diagnostic size, changing Qwen's source to its readout "
            f"changed MRR by {changes[0]:+.4f} toward BGE and {changes[1]:+.4f} "
            "toward Mixedbread with each selected target inventory held fixed. "
            "Changing Qwen's target inventory with the selected source held fixed "
            f"changed incoming MRR by {changes[2]:+.4f} from BGE and "
            f"{changes[3]:+.4f} from Mixedbread. The nominal document and expression "
            "intervals are recorded for every effect. This exploratory factorial "
            "separates source and inventory interventions; native sense improvement "
            "does not establish transferable geometry.\n"
        )
    rows = [
        "| Model | Selected view | Old macro | Selected macro | Sense gate | Experience gate |",
        "|---|---|---:|---:|---|---|",
    ]
    unknown_rows = [
        "| Model | Aliased recall | Aliased precision | Known coverage | Selective error | Unknown / grounding gates |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for m, n in numeric["native"].items():
        x = numeric["experience_primary"][m]
        rows.append(
            f"| {m} | {n['mode']} | {fmt(n['old']['alias_gated']['sense_balanced_accuracy'])} | {fmt(n['selected']['alias_gated']['sense_balanced_accuracy'])} | {n['sense_gate']} | {x['gate']} |"
        )
        p = n["calibration"][n["selected_unknown_policy"]]
        unknown_rows.append(
            f"| {m} | {fmt(p['aliased_recall']['value'])} | {fmt(p['aliased_precision']['value'])} | {fmt(p['known_coverage']['value'])} | {fmt(p['selective_error']['value'])} | {p['aliased_unknown_gate']} / {p['known_grounding_gate']} |"
        )
    transfer_rows = [
        "| Direction | 50k source-only MRR | Target-native MRR | Paired difference | Gate |",
        "|---|---:|---:|---:|---|",
    ]
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            r = transfers.get(f"primary-{a}-{b}-50000-0")
            transfer_rows.append(
                f"| {a} → {b} | {fmt(r['metrics']['ungated']['known_mrr']) if r else '—'} | {fmt(r['target_native_mrr']) if r else '—'} | {fmt(r['mrr_comparison']['estimate']) if r else '—'} | {r['noninferiority'] if r else 'BLOCKED_RESOURCE'} |"
            )
    body = f"""# Cycle 5 results

Qwen's context-complete readout improves fresh sense discrimination, but none of the three selected policies meets the calibrated-grounding targets. Automatic natural-dialogue corrections match the snapshot baseline, and transfer remains directional. All experimental defaults remain off. Controlled visibility, semantic discrimination, calibrated commitments and engineering correctness are separate gates; a positive result in one does not authorize autonomous grounding.

Models: **0** Qwen3-Embedding-0.6B, **1** BGE-M3, **2** mxbai-embed-large-v1. The frozen baseline is `84d73bacec7b3dff5584234b49eefdfb165ae321`. The [protocol](cycle-5-protocol.md), [selection lock](cycle-5-selection-lock.json), [calibration lock](cycle-5-calibration-lock.json), [numeric results](cycle-5-numeric-results.json), and [cell census](cycle-5-cell-registry.json) are the authoritative records.

## Fresh semantic results

{chr(10).join(rows)}

![Fresh native sense discrimination](cycle-5-native.svg)

Macro accuracy averages observations within known senses, senses within ambiguous expressions, then expressions. Any acceptable gold sense counts as correct. Gates use 2,000 paired document and expression bootstrap replicates and the preregistered Bonferroni families. Both adjusted lower bounds must pass. Mixedbread selected its unchanged native view, so its new-versus-old comparison is an exact zero control, not an improvement. BGE's native layer search was an adaptive development extension after all initial views failed the controlled target-switch test.

For Qwen, the old inventory had {qwen_audit["old"]["near_identical_same_head_pairs"]:,} near-identical same-head pairs among {qwen_audit["old"]["same_head_pairs"]:,} audited pairs; the selected readout has {qwen_audit["selected"]["near_identical_same_head_pairs"]:,} at the fixed cosine threshold of 0.999999. This supports the context-visibility diagnosis, while the separate calibration gates determine whether the resulting evidence supports commitments.

The holdout contains **5,000 MASC mentions**, including **3,381 known** and **822 aliased unknown** observations. It has only **27 ambiguous expressions**, **0 multiword mentions**, and **0 genuinely unresolved contexts**: the corresponding coverage targets or subgroup claims remain unmet. Source grouping uses original document parent directories, not proven independent authors or domains. WordNet 3.1 annotations are mapped by exact lemma key to the frozen 3.0 inventory; unresolvable mappings and conflicting source identities were excluded before selection. [Coverage and exclusions](cycle-5-corpus.json), [leakage audit](cycle-5-leakage-audit.json).

## Cross-model transfer and experience

Completed **{numeric["completed_primary_fits"]}/90 primary 1024D maps**, **{numeric["total_full_width_maps"]} total full-width fits** including controls/factorials, and **{numeric["compression_maps"]} compression fits**. Training sizes and seeds are reported separately; missing 50k cells never inherit a smaller cell's result. Source-only transfer encodes zero target queries; the target-native oracle is a separate arm.

All six 50k seed-0 primary comparisons and their 36 map controls completed. Three seeds completed through 10k for all directions; BGE–Mixedbread also completed all three seeds at 25k and 50k. The 16 missing primary cells are Qwen-related directions at 25k/50k for seeds 1/2. Remaining Qwen extraction stopped before the unchanged deadline because the fixed-order completion forecast exceeded the remaining budget even at the fastest observed saved-batch speed. This resource decision used input order and timings only; partial caches were retained. [Forecast and stop receipt](cycle-5-primary-stop-forecast.json), [final fit pass](cycle-5-final-fit.json), [scoring refresh](cycle-5-final-scoring-refresh.json).

{chr(10).join(transfer_rows)}

![Transfer learning curves across completed exact sizes and seeds](cycle-5-transfer.svg)

Full metrics, geometry, rank/conditioning, uncertainty and exact fit checksums are in the [fit registry](cycle-5-fit-registry.json) and [transfer results](cycle-5-transfer-results.json). [Paired factorial effects](cycle-5-factorial-results.json) hold inputs and 5k training pairs fixed while changing source or target-definition view. They do not isolate all contributions of normalization, map conditioning or retrieval scoring. No causal width attribution is made across checkpoints.

{factorial_summary}

Experiential inventories use fixed concepts and the first 5k training observations with 1/5/10/25 labels per supported sense. Unsupported concepts retain their definitions. The primary comparison is against the best development-selected control with the **same label budget**, including frequency/prior and ridge classifier controls. Definition-only comparisons have less supervision and are explicitly secondary. [Prototype audit](cycle-5-prototype-audit.json), [transferred experience](cycle-5-experiential-transfer-results.json).

Residual/displacement diagnostics reuse authored development interventions with matched occurrence carriers. They are exploratory, not fresh confirmation. Differences travel through the linear map only; the affine displacement reconstruction is checked numerically. Fresh WSD neutral extraction remains deferred under the fixed compute budget. Independent two-hop maps compose both matrices and offsets; routing remains disabled. [Controls](cycle-5-control-results.json), [residual diagnostic](cycle-5-residual-results.json).

## Calibration and unknowns

{chr(10).join(unknown_rows)}

These are point estimates; gate decisions also require conservative document/expression interval bounds, with an IID Wilson reference preventing a zero-error bootstrap from certifying zero risk. A missing precision or accepted-risk subgroup is inconclusive, and zero coverage never passes grounding. Empty-alias detection is reported separately from semantic aliased-unknown detection. Probability fits use calibration only, thresholds use development only, and no prior-shift correction is assumed. Multi-gold NLL uses total acceptable mass; Brier uses uniform mass over acceptable labels. [Calibration audit](cycle-5-calibration-audit.json).

## Natural evidence accumulation and actual integration

On **{natural["dialogues"]} natural MultiWOZ dialogues**, the evaluator treated **112 nonempty changes in annotated slot state** as correction events. Automatic packets corrected **58/112**, exactly matching full-prefix snapshot reconstruction. The paired improvement is **0**, with nominal and adjusted intervals **[0, 0]**: **{natural["gate"]}**. The gold packet oracle corrected 112/112 and has annotation access unavailable to the automatic method. All matched automatic/snapshot/hybrid arms use zero neural encoders; the hybrid is the same conservative fallback. This is task-state tracking, not unrestricted word-sense grounding.

Replay and **424 mid-dialogue restarts** produced zero posterior drift. Of 112 changes, 58 were corrected immediately, one a user turn later, and 53 remained censored. Exact automatic span precision against available source annotations was 0.1044 and recall 0.5818; categorical mentions are incompletely covered by those gold spans, so this is not exhaustive extraction precision. Coreference recovered 0/44 source `copy_from` links (7 predictions); correction links recovered 37/112 derived state-change links. Natural negation/modality/scope and second-human agreement were unavailable. Timing and link analyses added after the initial natural run are marked reporting extensions; the locked parser and primary result were unchanged. [Natural report](cycle-5-natural-dialogue-results.json).

Actual PeTTa/PLN retained-state inference passed 32 withdrawal/re-inference cycles against fresh truth-value rebuilds. The real persistent worker plus command bridge passed 16 authored updates and four restarts with zero posterior drift. Authoritative snapshots retire absent owned support and invalidate dependent conclusions. Strength/confidence remain separate from normalized candidate posteriors. Conversion calibration is an authored Bernoulli diagnostic, **not natural-language truth calibration**. The source-only neural worker and actual channel subprocess also ran; published hypotheses remain untrusted data and original message delivery is preserved. A matched natural-data quality comparison of no reasoning, relational compatibility and PLN with automatic versus gold annotations remains unexecuted. No hosted LLM loop ran. [PLN](cycle-5-pln.json), [PLN worker](cycle-5-pln-worker-results.json), [channel/encoder worker](cycle-5-worker.json).

## Engineering and limits

At 16,384 packets, indexed in-memory updates had p50 **{ledger["methods"]["indexed"]["p50_seconds"]:.6f} s**, versus **{ledger["methods"]["reference"]["p50_seconds"]:.3f} s** for the full-copy reference in the matched 16-update benchmark, with zero drift. Full-history persistence remains linear. A packet-only SQLite journal bounds replay to 255 events after a successful checkpoint, but its largest measured update including checkpoint took **{journal["max_update_seconds"]:.3f} s** and restart **{journal["restart_seconds"]:.3f} s**. It is an opt-in adapter; the worker's existing full-snapshot persistence remains unchanged. Dependency fanout and retained history prevent an O(1) claim. [Ledger](cycle-5-ledger-performance.json), [journal](cycle-5-journal-performance.json).

![Matched in-memory ledger update timings](cycle-5-ledger.svg)

FP32 application preserved development rankings and decisions but exceeded the locked posterior-error tolerance (maximum correctness-probability error 1.357e-6 versus 1e-6). FP64 remains the reference. Inference, exact occurrence caching, IPC, matrix batches and retrieval have separate measurements; cold-object timings do not clear the OS file cache. [Numerical performance](cycle-5-numerical-performance.json), [latency model 0](cycle-5-latency-0.json), [model 1](cycle-5-latency-1.json), [model 2](cycle-5-latency-2.json).

The 2560D final-token and marked-context views failed target-switch eligibility. The 4096D final-token view passed the controlled screen (23/40 target switches) in about 41 minutes. Its marked-context attempt was stopped when the measured completion forecast exceeded the remaining unchanged tier. The 5k paired pilot was projected far beyond that budget, so full-size high-width maps and trained-output MRL comparisons remain blocked. See the [visibility audit](cycle-5-context-visibility-audit.json) and [forecast/stop receipt](cycle-5-highwidth-stop-forecast.json). Frozen 768D models are retained prior regression evidence only. Additional E5/Jina/Voyage local candidates were deferred; commercial adapters remained unauthorized.

Sampled peak aggregate RSS: **{resource["peak_sampled_rss_gib"]:.2f} GiB**; peak new artifacts **{resource["peak_artifact_physical_gib"]:.2f} GiB**; minimum free disk **{resource["minimum_free_disk_gib"]:.2f} GiB**. API spend **$0**. CPU, storage and bandwidth costs are unmetered. The [resource report](cycle-5-resources.json) records the unchanged deadlines, sampled scope and every enforced stop. [Fresh tests](cycle-5-fresh-tests.json) and [cached reproduction](cycle-5-fresh-reproduction.json) reuse installed dependencies and verified vectors, not independent full re-encoding.

A temporary shard rename interrupted resource sampling for about {read("resource-monitor-repair", {}).get("sampling_gap_seconds", 0) / 60:.1f} minutes. The per-batch absolute inference deadline remained active, but peak resource use during that gap is unknown. The [preserved failure and recovery](cycle-5-resource-monitor-repair.json) records current measurements at restart and the bounded-retry, fail-closed repair. Sampled resource limits are not a claim of continuous measurement.

The next decision must follow calibrated evidence quality and natural correction gains. No result here enables automatic ontology promotion, reliability routing or autonomous grounding. The [package matrix](cycle-5-package-matrix.md) lists incomplete work and the [reproduction guide](cycle-5-reproduction.md) records lawful inputs and commands.
"""
    (out / "cycle-5-results.md").write_text(body)
    packages = [
        (
            "01",
            "Complete",
            "Baseline 133 tests, exact selected C4 fit reproduction, committed protocol and locks",
            "Fresh final data retain source/version/coverage limitations",
        ),
        (
            "02",
            "Complete with failed views",
            "Architecture contracts, controlled interventions, inventory tie audit",
            "Development screen is not final semantic validity; no forced gold for competing clues",
        ),
        (
            "03",
            "Complete",
            "Exact occurrence JSON carriers, native/final/EOS/repeat/marked/whole-message controls, cache and Unicode/padding checks",
            "Readouts may require separate forward passes per target; no single-pass claim",
        ),
        (
            "04",
            "Partial",
            "Three selected 1024D models and bounded Qwen 4B/8B screens",
            "Fresh 768D, additional local models and live provider quality absent",
        ),
        (
            "05",
            "Complete bounded grid",
            "Six inventory forms, matched label controls, versioned persistent experience, poison/withdrawal and transfer tests",
            "5k training pool limits supported senses; no unsupervised concept creation",
        ),
        (
            "06",
            "See exact census",
            f"{numeric['completed_primary_fits']}/90 primary maps; controls, compression and source-only scoring",
            "Missing exact sizes/seeds blocked; fresh residual corpus deferred",
        ),
        (
            "07",
            "Exploratory",
            "Paired view factorial, independent affine paths, canonical anchor and score fusion",
            "Normalization/scoring confounds unresolved; routing remains off",
        ),
        (
            "08",
            "Blocked full-size gate",
            "Measured 2560D/4096D screen results",
            "No substitute smaller fit for requested pilots/scaling/MRL",
        ),
        (
            "09",
            "Evaluated with shortfalls",
            "5,000 fresh final mentions, 822 aliased unknowns, locked policies and subgroup intervals",
            "27 rather than 200 ambiguous expressions; zero multiword/unresolved final mentions",
        ),
        (
            "10",
            "Evaluated; improvement gate fails",
            "200 natural dialogues, 112 corrections, exact replay and 424 restarts",
            "Automatic equals snapshot; missing scope gold and human double annotation",
        ),
        (
            "11",
            "Mechanics verified",
            "Real channel, neural worker, actual PLN retained state and combined persistent-worker snapshot bridge",
            "Authored truth conversion; matched automatic/gold no-reasoning/relational/PLN natural quality comparison and hosted LLM loop absent",
        ),
        (
            "12",
            "Bounded engineering complete",
            "Indexed updates, journal/checkpoints, randomized oracle, requested packet scales, precision and latency",
            "Worker full snapshots still linear; active-clue/fanout scale and adaptive scheduling remain limited",
        ),
        (
            "13",
            "Receipt-dependent",
            "Numeric results, all-cell census, figures, reproduction and fresh-checkout checks",
            "Publication SHA verified separately after final commit; no deployment authorization",
        ),
    ]
    (out / "cycle-5-package-matrix.md").write_text(
        "# Cycle 5 package matrix\n\nExecution completion and research gate success are separate. See [numeric gates](cycle-5-numeric-results.json) and [every planned cell](cycle-5-cell-registry.json).\n\n| WP | Status | Executed | Remaining limits |\n|---|---|---|---|\n"
        + "\n".join("| " + " | ".join(p) + " |" for p in packages)
        + "\n"
    )
    public_time = datetime.now(timezone.utc).isoformat()
    save(
        out / "cycle-5-publication-manifest.json",
        dict(
            generated_utc=public_time,
            input_artifacts_root=".semantic/cycle-5 (local ignored evidence directory)",
            final_gates=numeric["gates"],
            final_commit_sha="See verified publication response; this artifact is committed before that SHA exists",
        ),
    )


def figures(out, native, transfers, ledger):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "cycle5"})
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    ax.bar(
        x - 0.17,
        [native[m]["old"]["alias_gated"]["sense_balanced_accuracy"] for m in range(3)],
        0.34,
        label="Old view",
    )
    ax.bar(
        x + 0.17,
        [
            native[m]["selected"]["alias_gated"]["sense_balanced_accuracy"]
            for m in range(3)
        ],
        0.34,
        label="Selected eligible view",
    )
    ax.set(
        xticks=x,
        xticklabels=["Qwen 0.6B", "BGE-M3", "Mixedbread"],
        ylabel="Macro sense accuracy",
        ylim=(0, 1),
        title="Fresh MASC: fixed candidate inventory",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cycle-5-native.svg", metadata={"Date": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            pts = []
            for n in (1000, 5000, 10000, 25000, 50000):
                values = [
                    transfers[f"primary-{a}-{b}-{n}-{s}"]["metrics"]["ungated"][
                        "known_mrr"
                    ]
                    for s in range(3)
                    if f"primary-{a}-{b}-{n}-{s}" in transfers
                ]
                if values:
                    pts.append((n, float(np.mean(values))))
            if pts:
                ax.plot(*zip(*pts), marker="o", label=f"{a} → {b}")
    ax.set(
        xscale="log",
        xlabel="Exact paired training observations",
        ylabel="Known MRR",
        title="Transfer learning curves (mean completed seeds)",
    )
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cycle-5-transfer.svg", metadata={"Date": None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    sizes = [64, 256, 1024, 4096, 16384]
    for method in ("reference", "indexed"):
        ax.plot(
            sizes,
            [ledger["sizes"][str(n)]["methods"][method]["p50_seconds"] for n in sizes],
            marker="o",
            label=method,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Stored packets",
        ylabel="Update p50 seconds",
        title="Matched warm in-memory updates; persistence excluded",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cycle-5-ledger.svg", metadata={"Date": None})
    plt.close(fig)
    for path in out.glob("cycle-5-*.svg"):
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--destination", default="docs/semantic-perception")
    a = p.parse_args()
    run(a.root, a.destination)
