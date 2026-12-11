"""Post-lock reporting only: export fixed metrics, figures and resource evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle11_common import interval

ROOT = Path(".semantic/cycle-11")
DOCS = Path("docs/semantic-perception")


def read(name):
    return json.loads((ROOT / name).read_text())


def export():
    graph = read("graph-final/results.json")
    roles = read("role-final/results.json")
    chunks = read("chunk-final/results.json")
    relations = read("relations-final/results.json")
    learned = read("learned-coreference-final/results.json")
    cost = read("neural-cost-final/results.json")
    selection = json.loads((DOCS / "cycle-11-selection.json").read_text())
    engineering_pass = (
        all(
            read(path)["status"] == "PASS"
            for path in [
                "fresh-scenarios/results.json",
                "fresh-main-2/receipt.json",
                "fresh-main-restart/restart-receipt.json",
                "reasoning/results.json",
            ]
        )
        and read("jobs/fresh-suite.json")["status"] == "COMPLETED"
    )
    for name, value, drop in [
        ("component", graph, {"source", "stages", "mapped_relation"}),
        ("role", roles, {"source"}),
        ("chunk", chunks, {"source", "detail"}),
        ("relation", relations, {"source"}),
        ("learned-coreference", learned, {"source", "raw_clusters"}),
    ]:
        result = {k: v for k, v in value.items() if k != "records"}
        result["records"] = [
            {k: v for k, v in r.items() if k not in drop} for r in value["records"]
        ]
        if name == "relation":
            result["recognition"] = [
                {k: v for k, v in r.items() if k != "source"}
                for r in result["recognition"]
            ]
        save(DOCS / f"cycle-11-{name}-results.json", result)
    for source, name in [
        ("coreference-final/results.json", "coreference-results"),
        ("fresh-scenarios/results.json", "scenarios"),
        ("reasoning/results.json", "reasoning-results"),
        ("predicate-probes/results.json", "predicate-probes"),
        ("fresh-main-2/receipt.json", "main-receipt"),
        ("fresh-main-restart/restart-receipt.json", "main-restart-receipt"),
    ]:
        save(DOCS / f"cycle-11-{name}.json", read(source))
    save(DOCS / "cycle-11-neural-results.json", cost)
    maps = {}
    for n in [1000, 5000, 10000, 25000, 50000]:
        for suffix in ["forward", "reverse"]:
            value = read(f"alignment-final-{n}-{suffix}/results.json")
            maps[f"{n}-{suffix}"] = value
            save(DOCS / f"cycle-11-alignment-{n}-{suffix}-results.json", value)
    recognition = {}
    curves = defaultdict(
        lambda: dict(occurrences=0, accepted=0, correct=0, gold_link=0)
    )
    for row in relations["recognition"]:
        for method, values in row["methods"].items():
            total = recognition.setdefault(method, {k: 0 for k in values})
            for k, v in values.items():
                total[k] += v
        for point in row["coverage_risk"]:
            total = curves[point["threshold"]]
            total["occurrences"] += 1
            for k in ["accepted", "correct", "gold_link"]:
                total[k] += int(point[k])
    for values in recognition.values():
        values["antecedent_mrr"] = values["rr_sum"] / max(
            1, values["antecedent_queries"]
        )
        values["top1_accuracy"] = values["correct"] / max(
            1, values["antecedent_queries"]
        )
        values["nil_accuracy"] = values["nil_correct"] / max(1, values["nil_gold"])
    curve = [
        dict(
            threshold=k,
            **v,
            coverage=v["accepted"] / max(1, v["occurrences"]),
            risk=1 - v["correct"] / max(1, v["accepted"]) if v["accepted"] else None,
        )
        for k, v in sorted(curves.items())
    ]
    save(
        DOCS / "cycle-11-recognition-results.json",
        dict(
            methods=recognition,
            coverage_risk=curve,
            status=relations["recognition_status"],
            scope="All unique occurrences, including missing spans and NIL; fixed uncalibrated thresholds. Top-8 ranking is reported separately for cross-model gold-mention retrieval.",
        ),
    )
    # Confirmatory component contrasts use the preregistered source units.
    by_id = defaultdict(dict)
    for row in relations["records"]:
        by_id[row["id"]][(row["endpoints"], row["arm"])] = row
    primary = ("role", "event-trigger-linear")
    baseline = ("ranked", "pairwise-frozen-linear")
    rel_ci = interval(
        [
            r[primary]["relation"]["f1"] - r[baseline]["relation"]["f1"]
            for r in by_id.values()
        ]
    )
    coverage_ci = interval(
        [
            (r[primary]["candidate_coverage"] - r[baseline]["candidate_coverage"])
            / max(1, r[baseline]["gold_relations"])
            for r in by_id.values()
        ]
    )
    b = graph["summary"]["baseline"]["metrics"]["coreference"]
    c = graph["summary"]["full"]["metrics"]["coreference"]
    coref_ci = graph["contrasts"]["full"]["coreference"]
    coref_pass = (
        c["macro_f1"] - b["macro_f1"] >= 0.05
        and coref_ci.get("lower", -1) > 0
        and c["micro_precision"] > b["micro_precision"]
        and c["micro_recall"] >= b["micro_recall"] - 0.02
    )

    def coverage_sum(key):
        return sum(r[key]["candidate_coverage"] for r in by_id.values()) / max(
            1, sum(r[key]["gold_relations"] for r in by_id.values())
        )

    coverage_gain = coverage_sum(primary) - coverage_sum(baseline)
    relation_gain = (
        relations["summary"]["role-event-trigger-linear"]["macro_f1"]
        - relations["summary"]["ranked-pairwise-frozen-linear"]["macro_f1"]
    )
    comparisons = {
        mode: {
            k: sum(r[mode][k] for r in cost["records"])
            for k in ["forward_calls", "tokens", "seconds"]
        }
        for mode in ["contextual", "isolated", "batched"]
    }
    quality = cost["quality_contrast"]
    late_status = (
        "BLOCKED_MISSING_INPUT"
        if cost["failed_inputs"]
        else "PASS_COMPONENT"
        if quality.get("lower", -1) >= -0.01
        and comparisons["contextual"]["forward_calls"]
        < comparisons["isolated"]["forward_calls"]
        else "FAIL_NONINFERIORITY"
    )
    schedules = read("fresh-scenarios/results.json")["scheduling"]
    schedule_points = {
        k: next((r for r in v["trace"] if r["task_path_recall"] == 1), v["trace"][-1])
        for k, v in schedules.items()
    }
    saving = (
        1
        - schedule_points["event"]["operations"] / schedule_points["fifo"]["operations"]
    )
    gates = dict(
        native_engineering="PASS_FIXTURES" if engineering_pass else "FAIL_FIXTURES",
        independent_full_graph="BLOCKED_ANNOTATION",
        independent_qa="BLOCKED_ANNOTATION",
        independent_paraphrase="BLOCKED_ANNOTATION",
        coreference=dict(
            status="PASS_COMPONENT" if coref_pass else "FAIL_COMPONENT",
            baseline=b,
            composition=c,
            contrast=coref_ci,
        ),
        relations=dict(
            status="PASS_COMPONENT"
            if coverage_gain >= 0.15
            and relation_gain >= 0.05
            and rel_ci.get("lower", -1) > 0
            else "FAIL_COMPONENT",
            candidate_coverage_gain=coverage_gain,
            relation_f1_gain=relation_gain,
            relation_contrast=rel_ci,
            coverage_contrast=coverage_ci,
            comparison="Fixed event-trigger338/role candidate arm versus matched frozen398/ranked linear baseline; selected frozen398 positive classifier remains a separate cell. No independent full graph claim.",
        ),
        late_chunking=dict(
            status=late_status,
            quality=quality,
            cost=comparisons,
            documents=len(cost["records"]),
        ),
        anytime=dict(
            status="PASS_AUTHORED_OPERATIONS"
            if saving >= 0.25
            else "FAIL_AUTHORED_COST",
            operation_saving=saving,
            points=schedule_points,
            independent_gate="BLOCKED_ANNOTATION",
        ),
        calibration="UNAVAILABLE",
        learned_srl="UNAVAILABLE",
        permanent_promotion="DISABLED",
        transfer={},
    )
    for direction, spaces in selection["alignment"].items():
        suffix = "forward" if direction == "bge-to-mxbai" else "reverse"
        gates["transfer"][direction] = {}
        for space, chosen in spaces.items():
            value = maps[f"{chosen['pairs']}-{suffix}"]
            key = space + "-" + chosen["method"]
            gates["transfer"][direction][space] = dict(
                selection=chosen,
                native=value.get("results", {}).get(space + "-target-native"),
                mapped=value.get("results", {}).get(key),
                primary=value.get("contrasts", {}).get(
                    key, {"gate": value.get("status", "BLOCKED")}
                ),
                secondary=value.get("secondary_contrasts", {}).get(key),
            )
    save(DOCS / "cycle-11-gates.json", gates)
    cells = []
    for dataset, value in [
        ("graph", graph),
        ("roles", roles),
        ("chunks", chunks),
        ("relations", relations),
        ("learned-coreference", learned),
    ]:
        for name, metrics in value["summary"].items():
            cells.append(
                dict(dataset=dataset, method=name, status="EXECUTED", metrics=metrics)
            )
    for n in [1000, 5000, 10000, 25000, 50000]:
        for suffix in ["forward", "reverse"]:
            fit = read(f"alignment-{n}-{suffix}/fits.json")
            for space, meta in fit["spaces"].items():
                cells.append(
                    dict(
                        dataset="alignment",
                        direction=fit["direction"],
                        space=space,
                        requested=n,
                        status=meta["status"],
                        available=meta["available"],
                        used=meta.get("used", 0),
                        metrics=maps[f"{n}-{suffix}"].get("results", {}),
                    )
                )
    save(
        DOCS / "cycle-11-cell-registry.json",
        dict(
            cells=cells,
            gates=gates,
            scope="Execution is separate from gate acceptance; oracle and authored cells are explicitly named",
            illustrative_zero_error_bound=dict(
                fixtures=9,
                observed=0,
                wilson_upper_95=3.8416 / (9 + 3.8416),
                scope="Illustrative only: authored dependent fixtures are not a population sample",
            ),
        ),
    )
    figures(graph, roles, relations, maps, comparisons, schedule_points)
    print(json.dumps(gates))


def figures(graph, roles, relations, maps, cost, schedules):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )

    def finish(fig, name):
        for suffix in ["png", "svg", "pdf"]:
            fig.savefig(DOCS / f"cycle-11-{name}.{suffix}", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = ["Trigger", "Argument head", "Role label", "Event grouping"]
    x = np.arange(4)
    width = 0.34
    for offset, method, label in [
        (-width / 2, "baseline", "Frozen Cycle 10"),
        (width / 2, "composition", "Composition"),
    ]:
        values = [
            roles["summary"][method]["metrics"][k]["macro_f1"]
            for k in ["trigger", "argument", "role", "grouping"]
        ]
        axes[0].bar(x + offset, values, width, label=label)
    axes[0].set_xticks(x, names, rotation=20, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Macro F1")
    axes[0].set_title("UP English EWT component gold")
    axes[0].legend(fontsize=8)
    names = ["Frozen", "Selective", "Learned"]
    learned = read("learned-coreference-final/results.json")["summary"]["learned64"][
        "metrics"
    ]["coreference"]
    values = [
        graph["summary"][m]["metrics"]["coreference"]["macro_f1"]
        for m in ["baseline", "full"]
    ] + [learned["macro_f1"]]
    axes[1].bar(names, values, color=["#56789c", "#ca8542", "#57977b"])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("End-to-end pair macro F1")
    axes[1].set_title("Re-DocRED entity clusters")
    fig.suptitle("Independent component labels; no full contextual graph score")
    fig.tight_layout()
    finish(fig, "component-quality")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
    for row, suffix in enumerate(["forward", "reverse"]):
        for col, space in enumerate(["atom", "relation"]):
            ax = axes[row, col]
            ns = [1000, 5000, 10000, 25000] + ([50000] if space == "relation" else [])
            for method in ["procrustes", "ridge", "spectral", "identity"]:
                ax.plot(
                    ns,
                    [
                        maps[f"{n}-{suffix}"]["results"][space + "-" + method]["mrr"]
                        for n in ns
                    ],
                    marker="o",
                    label=method,
                )
            native = maps[f"{ns[-1]}-{suffix}"]["results"][space + "-target-native"][
                "mrr"
            ]
            ax.axhline(native, color="black", linestyle="--", label="target native")
            ax.set_ylim(0, 1)
            ax.set_xscale("log")
            ax.set_xticks(ns, [str(n // 1000) + "k" for n in ns])
            ax.set_title(
                ("BGE → Mixedbread" if suffix == "forward" else "Mixedbread → BGE")
                + " / "
                + space
            )
            ax.set_ylabel("MRR")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Exact distinct pairs; 50k atom cells blocked (31,229 available)")
    fig.tight_layout()
    finish(fig, "transfer-quality")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(
        ["Contextual", "Isolated", "Batch 8"],
        [cost[k]["forward_calls"] for k in ["contextual", "isolated", "batched"]],
    )
    axes[0].set_ylabel("Measured BGE forwards")
    axes[0].set_title("First 24 final sources: identical target pools")
    axes[1].bar(list(schedules), [v["operations"] for v in schedules.values()])
    axes[1].set_ylabel("Stage operations to complete task paths")
    axes[1].set_title("Authored scheduling workload; costs include queries")
    fig.tight_layout()
    finish(fig, "cost-quality")


def resources():
    jobs = []
    samples = []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        if path.name.endswith(".lease.json"):
            continue
        job = json.loads(path.read_text())
        assert job["status"] != "RUNNING", path
        jobs.append(job)
        sample_path = path.with_suffix(".samples.jsonl")
        samples.extend(
            dict(job=path.stem, **json.loads(line))
            for line in sample_path.read_text().splitlines()
        )
    result = dict(
        jobs=jobs,
        peak_registered_rss_bytes=max(s["rss_bytes"] for s in samples),
        peak_artifact_bytes=max(s["artifact_bytes"] for s in samples),
        minimum_free_bytes=min(s["free_bytes"] for s in samples),
        maximum_sample_gap_seconds=max(s["gap_seconds"] for s in samples),
        sum_registered_job_seconds=sum(j.get("seconds", 0) for j in jobs),
        scope="Registered overlapping process trees, not a whole-host profiler; summed job times overlap; reused weights/environment excluded; metadata/publication outside supervisor",
    )
    save(DOCS / "cycle-11-resources.json", result)
    with (DOCS / "cycle-11-resource-samples.jsonl").open("w") as f:
        for row in samples:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    failures = [j for j in jobs if j["status"] != "COMPLETED"]
    save(
        DOCS / "cycle-11-failure-census.json",
        dict(
            failed_jobs=failures,
            training_failed_inputs=read("neural-train-complete/summary.json")[
                "failed_documents"
            ],
            development_cell_failures=[
                dict(arm=r["arm"], id=r["id"], failure=r["failure"])
                for r in read("graph-development/results.json")["records"]
                if r["failure"]
            ],
            corrections=[
                "Ownership probe: temporal NER excluded as pronoun antecedent; visit/content roles corrected before lock",
                "Native attention traverses nested role values; 14 development full-arm failures retained",
                "Role oracle head-kind merge and no-role readback metadata fixed before lock; original development output retained",
                "Original training aborted on tokenizer-dropped Kannada U+0CC6; 166 caches retained and checksum-reused; three rejected training inputs retained",
                "First role restart output exceeded existing 5,000-character tool cap; bounded valid JSON pages added before lock",
                "Reverse 50k development evaluation started before its fit receipt existed; failed output retained, rerun with new job/directory",
                "Selection metadata first used syntax instead of syntactic receipt key; no lock was written, fixed before final access",
                "Fresh main under concurrent load exceeded unchanged five-second tool deadline; original timeout/crash retained, identical code rerun after heavy work",
            ],
            warning_scope="Tokenizer long-sequence warning precedes explicit verified windowing; deprecations retained in private logs; not silently counted as successful failed cells",
        ),
    )
    artifacts = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        mode = path.stat().st_mode & 0o777
        if mode == 0:
            path.chmod(0o600)
        try:
            checksum = sha(path)
        finally:
            path.chmod(mode)
        artifacts.append(
            dict(
                path=str(path.relative_to(ROOT)),
                bytes=path.stat().st_size,
                sha256=checksum,
            )
        )
    save(
        DOCS / "cycle-11-artifact-manifest.json",
        dict(
            root=str(ROOT),
            artifacts=artifacts,
            scope="Private source text, weights, vectors and journals remain outside Git; publication transport receipt created afterward is not self-hashed",
        ),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "jobs"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resources", action="store_true")
    args = p.parse_args()
    resources() if args.resources else export()
