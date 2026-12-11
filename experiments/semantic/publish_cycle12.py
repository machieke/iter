"""Post-freeze export of fixed component metrics, intervals and authored receipts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .cycle4_corpus import save
from .cycle12_common import interval

ROOT = Path(".semantic/cycle-12")
DOCS = Path("docs/semantic-perception")


def read(name):
    return json.loads((ROOT / name).read_text())


def paired(records, primary, baseline, value, arm=lambda r: r["arm"]):
    rows = defaultdict(dict)
    for r in records:
        rows[r["id"]][arm(r)] = r
    groups = defaultdict(list)
    for values in rows.values():
        if primary in values and baseline in values:
            groups[values[primary]["source"]].append(
                value(values[primary]) - value(values[baseline])
            )
    return interval([float(np.mean(v)) for v in groups.values()])


def export():
    selection = json.loads((DOCS / "cycle-12-selection.json").read_text())
    reg = read("registration-final/results.json")
    ids = read("identity-final/results.json")
    rel = read("relations-final/results.json")
    roles = read("roles-final/results.json")
    cost = read("neural-cost-final/results.json")
    for name, value in [
        ("registration", reg),
        ("identity", ids),
        ("relation", rel),
        ("role", roles),
        ("neural", cost),
    ]:
        value = dict(value)
        value["records"] = [
            {k: v for k, v in r.items() if k != "source"} for r in value["records"]
        ]
        save(DOCS / f"cycle-12-{name}-results.json", value)
    ci = {}
    for dataset, name in [
        ("component", "mention_recall"),
        ("role", "argument_head_recall"),
    ]:
        ci[name] = paired(
            [r for r in reg["records"] if r["dataset"] == dataset],
            selection["registration"]["policy"],
            "frozen",
            lambda r: r["metrics"]["recall"],
            lambda r: r["policy"],
        )
    ip = selection["identity"]["policy"] + "/" + str(selection["identity"]["bound"])
    ci["identity_f1"] = paired(
        ids["records"], ip, "frozen-strict64", lambda r: r["coreference"]["f1"]
    )
    ci["identity_precision"] = paired(
        ids["records"],
        ip,
        "frozen-strict64",
        lambda r: r["coreference"].get(
            "precision", r["coreference"]["tp"] / max(1, r["coreference"]["predicted"])
        ),
    )
    rp = selection["relation"]["policy"] + "/linear"
    ci["relation_candidate_recall"] = paired(
        rel["records"],
        rp,
        "baseline/linear",
        lambda r: r["candidate_coverage"] / max(1, r["gold_relations"]),
    )
    ci["relation_f1"] = paired(
        rel["records"], rp, "baseline/linear", lambda r: r["relation"]["f1"]
    )
    ci["late_chunking"] = cost["quality_contrast"]
    save(DOCS / "cycle-12-primary-contrasts.json", ci)

    def gain(name, threshold):
        r = ci[name]
        return r.get("mean", -1) >= threshold and r.get("lower", -1) > 0

    forwards = {
        arm: sum(r[arm]["forward_calls"] for r in cost["records"])
        for arm in ["contextual", "isolated", "batched"]
    }
    gates = dict(
        native_mention="PASS"
        if gain("mention_recall", 0.15)
        and ci["argument_head_recall"].get("lower", -1) >= -0.02
        else "FAIL",
        identity="PASS"
        if gain("identity_f1", 0.05)
        and ids["summary"][ip]["micro_precision"]
        > ids["summary"]["frozen-strict64"]["micro_precision"]
        else "FAIL",
        relation_candidate="PASS"
        if gain("relation_candidate_recall", 0.15)
        else "FAIL",
        relation_f1="PASS" if gain("relation_f1", 0.05) else "FAIL",
        late_chunking="PASS_COMPONENT_FIXED_SCORER"
        if len(cost["records"]) == 24
        and not cost["failed_inputs"]
        and ci["late_chunking"].get("lower", -1) >= -0.01
        and forwards["contextual"] < min(forwards["isolated"], forwards["batched"])
        else "FAIL_OR_INCONCLUSIVE",
        full_contextual_graph="BLOCKED_ANNOTATION",
        independent_downstream_qa="BLOCKED_ANNOTATION",
        selective_calibration="BLOCKED_ANNOTATION",
        independent_lazy_utility="BLOCKED_ANNOTATION",
    )
    gates["native_mechanics"] = (
        "PASS"
        if all(
            read(p)["status"] == "PASS"
            for p in [
                "fresh-scenarios/results.json",
                "fresh-main-2/receipt.json",
                "fresh-main-restart/restart-receipt.json",
            ]
        )
        and read("jobs/fresh-suite.json")["status"] == "COMPLETED"
        else "FAIL"
    )
    save(
        DOCS / "cycle-12-gates.json",
        dict(
            gates=gates,
            forwards=forwards,
            independent_reviewed_messages=0,
            independent_reviewed_sequences=0,
            scope="Component gates use annotation-relative labels; authored mechanics are not independent semantic quality",
        ),
    )
    for source, name in [
        ("fresh-scenarios/results.json", "scenarios"),
        ("fresh-main-2/receipt.json", "main-receipt"),
        ("fresh-main-restart/restart-receipt.json", "main-restart-receipt"),
        ("native-growth/results.json", "growth"),
        ("corpus-verification.json", "corpus-verification"),
        ("fit-verification.json", "fit-verification"),
        ("relation-fits/fits.json", "relation-fits"),
    ]:
        save(DOCS / f"cycle-12-{name}.json", read(source))
    ranking = {}
    for r in ids["records"]:
        if "ranking" not in r:
            continue
        total = ranking.setdefault(r["arm"], defaultdict(float))
        for k, v in r["ranking"].items():
            total[k] += v
    for v in ranking.values():
        v["candidate_recall"] = 1 - v["candidate_misses"] / max(
            1, v["antecedent_queries"]
        )
        v["mrr"] = v["rr_sum"] / max(1, v["antecedent_queries"])
        v["mention_acceptance_coverage"] = v["accepted"] / max(1, v["occurrences"])
        v["nil_precision"] = v["nil_correct"] / max(
            1, v["occurrences"] - v["missing_mentions"] - v["accepted"]
        )
        v["nil_recall"] = v["nil_correct"] / max(1, v["nil_gold"])
        v["accepted_precision"] = (
            v["accepted_correct"] / v["accepted"] if v["accepted"] else None
        )
    save(
        DOCS / "cycle-12-identity-diagnostics.json",
        dict(
            methods=ranking,
            calibration="UNAVAILABLE; no independent contextual negatives; zero commitments do not pass",
            partition_scope="Secondary MUC/B3/CEAF-e on gold-mention universe with missing singletons; primary pairs include all outputs",
        ),
    )
    figdir = DOCS / "cycle-12-figures"
    figdir.mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, dataset, title in [
        (axes[0], "component", "Native mention recall"),
        (axes[1], "role", "Native argument-head recall"),
    ]:
        labels = ["frozen", "quotas", "union", "high-recall"]
        values = [
            np.mean(
                [
                    r["metrics"]["recall"]
                    for r in reg["records"]
                    if r["dataset"] == dataset and r["policy"] == p
                ]
            )
            for p in labels
        ]
        ax.bar(labels, values, color=["#7b8490", "#426f9a", "#426f9a", "#16877e"])
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    labels = ["baseline", "ranked", "local", "cross-sentence", "semantic", "union"]
    values = [rel["summary"][p + "/linear"]["macro_candidate_recall"] for p in labels]
    axes[2].bar(labels, values, color="#9c6238")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Document relation candidate recall")
    axes[2].tick_params(axis="x", rotation=40)
    fig.suptitle("Cycle 12: fresh public component cohorts; not full semantic gold")
    fig.tight_layout()
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(figdir / f"coverage.{suffix}", dpi=150)
    plt.close(fig)
    schedules = read("fresh-scenarios/results.json")["scheduling"]["policies"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ["fifo", "random", "local", "event", "task", "oracle"]:
        trace = schedules[name]["trace"]
        ax.step(
            [r["seconds"] for r in trace],
            [r["utility"] for r in trace],
            where="post",
            label=name,
        )
    ax.set(
        xlabel="Measured elapsed seconds, including registration and native queries",
        ylabel="Authored target-frame recall",
        title="Scheduling mechanics only — independent utility gate blocked",
    )
    ax.legend()
    fig.tight_layout()
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(figdir / f"anytime.{suffix}", dpi=150)
    plt.close(fig)
    for path in figdir.glob("*.svg"):
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
    print(json.dumps(dict(gates=gates, contrasts=ci, forwards=forwards)), flush=True)


def resources():
    jobs, samples = [], []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        if path.name.endswith(".lease.json"):
            continue
        job = json.loads(path.read_text())
        assert job["status"] != "RUNNING", path
        jobs.append(job)
        sampling = path.with_suffix(".samples.jsonl")
        if sampling.exists():
            samples.extend(
                dict(job=path.stem, **json.loads(line))
                for line in sampling.read_text().splitlines()
            )
    result = dict(
        jobs=jobs,
        peak_registered_rss_bytes=max(s["rss_bytes"] for s in samples),
        peak_artifact_bytes=max(s["artifact_bytes"] for s in samples),
        minimum_free_bytes=min(s["free_bytes"] for s in samples),
        maximum_sample_gap_seconds=max(s["gap_seconds"] for s in samples),
        unhealthy_samples=sum(not s["healthy"] for s in samples),
        sum_registered_job_seconds=sum(j.get("seconds", 0) for j in jobs),
        scope="Overlapping registered process trees, not a whole-host profiler. Job times overlap. Existing weights and environment excluded. Metadata, edits, hashes and publication verification outside supervision.",
        revision_scope="Development jobs may include dirty edits later frozen; all final/fresh jobs use clean d519fd5dc32901759bdb1d48f93725f24bd1af39",
    )
    save(DOCS / "cycle-12-resources.json", result)
    with (DOCS / "cycle-12-resource-samples.jsonl").open("w") as f:
        for row in samples:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    neural = {}
    for path in sorted(ROOT.glob("neural-*/summary.json")):
        value = json.loads(path.read_text())
        neural[path.parent.name] = dict(
            counts=value["counts"],
            reused_documents=value.get("reused_documents", 0),
            failed_documents=value["failed_documents"],
        )
    controls = {
        name: {
            k: read(name + "/results.json")[k]
            for k in ["total_forwards", "total_tokens"]
        }
        for name in ["neural-cost-development", "neural-cost-final"]
    }
    learned = {}
    for name in ["learned-development", "learned-final"]:
        value = read(name + "/results.json")
        learned[name] = dict(
            forwards=value["forward_calls"],
            padded_tokens=sum(r["padded_tokens"] or 0 for r in value["forwards"]),
        )
        sanitized = dict(
            value,
            records=[
                dict(
                    r,
                    detail={
                        k: v for k, v in r["detail"].items() if k != "raw_clusters"
                    },
                )
                for r in value["records"]
            ],
        )
        save(DOCS / ("cycle-12-" + name + ".json"), sanitized)
    save(
        DOCS / "cycle-12-neural-ledger.json",
        dict(
            encoded_jobs=neural,
            controls=controls,
            learned=learned,
            measured_bge_forwards=sum(v["counts"]["forwards"] for v in neural.values())
            + sum(v["total_forwards"] for v in controls.values()),
            measured_bge_tokens=sum(v["counts"]["tokens"] for v in neural.values())
            + sum(v["total_tokens"] for v in controls.values()),
            paid_api_usd=0,
            paid_gpu_usd=0,
            scope="All attempted successful encoder jobs, including superseded candidates; cache reuse charged once; FastCoref separately counted. CPU/electricity unpriced.",
        ),
    )
    failures = []
    cell_ledger = []
    for folder in [
        "registration-development",
        "identity-development",
        "identity-development-2",
        "identity-development-3",
        "relations-development",
        "relations-development-2",
        "relations-development-3",
        "roles-development-2",
        "roles-development-3",
        "registration-final",
        "identity-final",
        "relations-final",
        "roles-final",
    ]:
        value = read(folder + "/results.json")
        for r in value["records"]:
            errors = {
                k: v
                for k, v in r.items()
                if k in {"failure", "encoder_failure", "resolver_failure"} and v
            }
            if errors:
                failures.append(
                    dict(
                        job=folder,
                        id=r["id"],
                        arm=r.get("arm", r.get("policy")),
                        errors=errors,
                    )
                )
        cell_ledger.append(
            dict(
                job=folder,
                cells=len(value["records"]),
                status="COMPLETED_WITH_RETAINED_FAILURES"
                if any(r.get("failure") for r in value["records"])
                else "COMPLETED",
                sha256=__import__("hashlib")
                .sha256((ROOT / folder / "results.json").read_bytes())
                .hexdigest(),
            )
        )
        if "development" in folder:
            save(
                DOCS / ("cycle-12-" + folder + "-summary.json"),
                {k: v for k, v in value.items() if k != "records"},
            )
    save(
        DOCS / "cycle-12-failure-census.json",
        dict(
            failed_process_attempts=[j for j in jobs if j["status"] != "COMPLETED"],
            failed_cells=failures,
            amendments=[
                "Native builder tuple and registered occurrence ID integration fixed during development",
                "Candidate v1 overlap and v2 shared universe corrected before freeze; superseded outputs retained",
                "Role driver missing import stopped and rerun",
                "Authored prior fixture attempted immutable removal; rerun with alternate input seed set",
                "Literal true/false/null query output converted to strings before freeze; affected development cases rerun",
                "Fresh main first attempt exceeded existing five-second tool deadline under concurrent load; unchanged frozen code rerun after numerical jobs completed",
                "Additional authored ownership probe corrected its expected predicate name from own to owns; implementation unchanged",
            ],
            research_gates=read_public("cycle-12-gates.json"),
        ),
    )
    save(
        DOCS / "cycle-12-cell-registry.json",
        dict(
            executed=cell_ledger,
            planned_registry="cycle-12-planned-cells.json",
            blocked=[
                "Independent full graph and QA",
                "Calibrated selective identity",
                "Population lazy utility",
                "New transfer alignment quality: no map admitted",
            ],
            growth=read("native-growth/results.json")["records"],
            scope="Registration finals are actual native insertion; identity/relation cells persist cached comparison atoms, not online interpretation latency. Oracle scheduling and growth vectors are authored/synthetic mechanics.",
        ),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "jobs"}))


def read_public(name):
    return json.loads((DOCS / name).read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resources", action="store_true")
    a = p.parse_args()
    resources() if a.resources else export()
