"""Render the locked candidate/transfer comparisons from published aggregate metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw(directory="docs/semantic-perception"):
    directory = Path(directory)
    primary = json.loads((directory / "cycle-6-primary-metrics.json").read_text())
    alignment = json.loads((directory / "cycle-6-alignment-metrics.json").read_text())
    names = {"0": "Qwen", "1": "BGE", "2": "Mixedbread"}
    candidate_labels = {
        "candidate-0": "Relevance vs Mixedbread",
        "candidate-1": "NLI vs Mixedbread",
        "linear-candidate-0": "Linear + relevance vs linear",
        "linear-candidate-1": "Linear + NLI vs linear",
    }
    panels = [
        (
            "Candidate discrimination",
            "Paired macro accuracy difference",
            0.05,
            [
                (candidate_labels[k], v["paired_macro"])
                for k, v in primary["comparisons"].items()
            ],
        ),
        (
            "Global dictionary transfer",
            "MRR difference vs target-native",
            -0.05,
            [
                (
                    names[k.split("-")[0]] + " → " + names[k.split("-")[1]],
                    v["comparison"],
                )
                for k, v in alignment["directions"].items()
            ],
        ),
    ]
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), layout="constrained")
    for ax, (title, xlabel, threshold, rows) in zip(axes, panels):
        for y, (label, comparison) in enumerate(rows):
            point = comparison["estimate"]
            lower = min(g["adjusted"][0] for g in comparison["groups"].values())
            upper = max(g["adjusted"][1] for g in comparison["groups"].values())
            ax.errorbar(
                point,
                y,
                xerr=[[point - lower], [upper - point]],
                fmt="o",
                color="#9b3141",
                capsize=4,
                linewidth=1.6,
            )
        ax.axvline(0, color="#7b8490", linewidth=0.8)
        ax.axvline(threshold, color="#267c78", linestyle="--", linewidth=1.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#e4e6e9", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08, y=0.2)
    fig.suptitle(
        "Cycle 6 · Fresh FEWS holdout · 3,828 known mentions\n"
        "Bars: envelope of source/expression adjusted bootstrap CIs; dashed: preregistered margin",
        fontsize=11,
    )
    for suffix in ("png", "svg", "pdf"):
        path = directory / ("cycle-6-comparisons." + suffix)
        fig.savefig(path, dpi=180)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(fig)


if __name__ == "__main__":
    draw()
