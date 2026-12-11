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
                "fresh-main/receipt.json",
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
        ("fresh-main/receipt.json", "main-receipt"),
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
        v["eligible_acceptance_coverage"] = v["accepted"] / max(
            1, v["antecedent_queries"]
        )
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


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    export()
