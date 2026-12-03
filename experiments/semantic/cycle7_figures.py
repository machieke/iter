"""Standalone publication figures from frozen aggregate Cycle 7 metrics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def run(root):
    root = Path(root)
    public = Path("docs/semantic-perception")
    load = lambda name: json.loads((root / (name + ".json")).read_text())
    spectra = load("spectral-diagnostics")
    alignment = load("alignment-results")
    width = load("width-results")
    memory = load("performance")
    active = load("active-results")
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "savefig.dpi": 180})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    names = ["Qwen 0.6B", "BGE layer 12", "Mixedbread target token"]
    ax = axes[0, 0]
    for m in range(3):
        values = np.array(spectra["models"][f"spectra-{m}-5000-0"]["eigenvalues"])
        ax.semilogy(
            np.arange(1, len(values) + 1), values / values.sum(), label=names[m]
        )
    ax.set(
        title="Training covariance spectrum",
        xlabel="Ordered component",
        ylabel="Fraction of variance",
    )
    ax.legend(fontsize=7)
    ax = axes[0, 1]
    directions = list(alignment["directions"])
    x = np.arange(len(directions))
    gains = [
        alignment["directions"][d]["gain_comparison"]["estimate"] for d in directions
    ]
    low = []
    high = []
    for d, gain in zip(directions, gains):
        c = alignment["directions"][d]["gain_comparison"]
        bounds = [v["adjusted"] for v in c["groups"].values() if v["adjusted"]]
        low.append(gain - min(v[0] for v in bounds))
        high.append(max(v[1] for v in bounds) - gain)
    ax.errorbar(x, gains, yerr=[low, high], fmt="o", capsize=3)
    ax.axhline(0.03, color="darkred", ls="--", label="Gain threshold")
    ax.axhline(0, color="gray", lw=0.8)
    model_labels = {"0": "Q", "1": "B", "2": "M"}
    ax.set_xticks(
        x, ["→".join(model_labels[m] for m in d.split("-")) for d in directions]
    )
    ax.set(
        title="Transfer gain (Q = Qwen, B = BGE, M = Mixedbread)",
        ylabel="Global MRR difference",
    )
    ax.legend(fontsize=7)
    ax = axes[0, 2]
    for m in range(3):
        methods = width["models"][str(m)]["methods"]
        xx = []
        yy = []
        for w in (64, 128, 256, 512, 1024):
            v = methods["fixed-full" if w == 1024 else f"fixed-{w}"]
            xx.append(w)
            yy.append(v["global_mrr"])
        ax.plot(xx, yy, "o-", label=names[m])
        v = methods["conditional"]
        ax.scatter([v["mean_width"]], [v["global_mrr"]], marker="x", s=70)
    ax.set(
        title="Width–quality curve (× = conditional)",
        xlabel="Mean dimensions",
        ylabel="Global MRR",
    )
    ax.legend(fontsize=7)
    ax = axes[1, 0]
    labels = []
    savings = []
    end = []
    for m in range(3):
        v = width["models"][str(m)]["methods"]["conditional"]
        labels.append(names[m])
        savings.append(100 * v["cost"]["saving"])
        end.append(100 * v["end_to_end"]["estimated_total_saving"])
    xx = np.arange(3)
    ax.bar(xx - 0.18, savings, 0.36, label="Measured retrieval/transform")
    ax.bar(xx + 0.18, end, 0.36, label="Estimated total incl. encoder")
    ax.axhline(25, ls="--", color="darkred")
    ax.set_xticks(xx, labels, rotation=12)
    ax.set(title="Conditional savings; all quality–cost gates fail", ylabel="Percent")
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    for method in ("indexed", "reference"):
        vals = [
            memory["cells"][f"{n}/64"]["methods"][method]["update_seconds"]
            for n in (64, 1024, 16384)
        ]
        ax.loglog([64, 1024, 16384], vals, "o-", label=method)
    ax.set(
        title="Withdrawal/update cost, fanout 64",
        xlabel="History packets",
        ylabel="Seconds",
    )
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    policies = ["base", "episodic", "conditional", "fixed", "global_policy", "random"]
    vals = [active["models"][p]["mean_task_binding_f1"] for p in policies]
    ax.bar(np.arange(len(policies)), vals)
    ax.set_xticks(np.arange(len(policies)), policies, rotation=25)
    ax.set(
        title="Active evidence: task-state diagnostic",
        ylabel="Mean task-binding F1",
        ylim=(0, 1),
    )
    ax.text(
        0.02,
        0.97,
        "Independent semantic quality: unavailable",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    fig.suptitle(
        "Cycle 7 — frozen fresh evaluation and bounded engineering diagnostics",
        fontsize=13,
    )
    for suffix in ("svg", "png", "pdf"):
        path = public / ("cycle-7-comparisons." + suffix)
        fig.savefig(path)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    run(a.root)
