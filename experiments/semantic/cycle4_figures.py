"""Standalone scientific figures from completed, locked Cycle 4 results."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .cycle4 import PAIRS, SIZES

LABELS = ["Qwen 0.6B", "BGE-M3", "Mixedbread", "Qwen 4B"]
COLORS = ["#16608d", "#ba522d", "#27835b", "#8055a5", "#777777"]


def run(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((root / "results.json").read_text())
    methods = report["methods"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "iter-cycle-4",
        }
    )

    def metric(name, key="known_mrr", policy="ungated"):
        value = (
            methods.get(name, {})
            .get("metrics", {})
            .get("source_disjoint", {})
            .get(policy, {})
            .get(key)
        )
        return np.nan if value is None else value

    def save(name, figure):
        svg = output / (name + ".svg")
        figure.savefig(svg, bbox_inches="tight", metadata={"Date": None})
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
        figure.savefig(output / (name + ".png"), bbox_inches="tight", dpi=160)
        plt.close(figure)

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (a, b) in zip(axes.flat, PAIRS):
        values = np.array(
            [
                [metric(f"absolute-{a}-{b}-{n}-{seed}") for seed in range(3)]
                for n in SIZES
            ]
        )
        ax.plot(SIZES, np.nanmean(values, axis=1), marker="o", color=COLORS[a])
        ax.fill_between(
            SIZES,
            np.nanmin(values, axis=1),
            np.nanmax(values, axis=1),
            color=COLORS[a],
            alpha=0.15,
        )
        ax.axhline(metric(f"native-{b}"), color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{LABELS[a]} → {LABELS[b]}")
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    fig.supxlabel("Paired training mentions (nested samples)")
    fig.supylabel("Strict-source ungated known-sense MRR")
    fig.suptitle(
        "Native 1024D transfer • band: three-seed range; dashed: target-native reference"
    )
    save("cycle-4-samples", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    dimensions = [16, 64, 128, 256, 512, 768, 1024]
    for ax, (a, b) in zip(axes, [(0, 1), (1, 0)]):
        for color, kind in zip(COLORS, ["pca", "random_projection"]):
            values = np.array(
                [
                    [metric(f"{kind}-{a}-{b}-{d}-{seed}") for seed in range(3)]
                    for d in dimensions
                ]
            )
            ax.plot(
                dimensions,
                np.nanmean(values, axis=1),
                marker="o",
                color=color,
                label=kind.replace("_", " "),
            )
            ax.fill_between(
                dimensions,
                np.nanmin(values, axis=1),
                np.nanmax(values, axis=1),
                color=color,
                alpha=0.12,
            )
        ax.axhline(
            metric(f"absolute-{a}-{b}-50000-0"),
            color="black",
            linestyle="--",
            label="full native transfer (seed 0)",
        )
        ax.set_title(f"{LABELS[a]} → {LABELS[b]}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.set_xlabel("Shared projection width")
    axes[0].set_ylabel("Strict-source ungated MRR")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "50k training • projected queries lifted into unchanged native inventory • three-seed range"
    )
    save("cycle-4-dimensions", fig)

    auxiliary = json.loads((root / "auxiliary-results.json").read_text())["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, model in zip(axes, (0, 2, 3)):
        points = []
        if model == 3:
            for d in (64, 128, 256, 512, 768, 1024, 1536, 2048, 2560):
                name = f"unprompted-final-MRL-3-{d}"
                if name in methods:
                    points.append((d, metric(name)))
        else:
            dimensions = (64, 128, 256, 512, 768, 1024) if model == 0 else (512, 1024)
            for d in dimensions:
                name = (
                    f"native-intended-output-{model}"
                    if d == 1024
                    else f"native-MRL-{model}-{d}"
                )
                if name in auxiliary:
                    points.append(
                        (d, auxiliary[name]["source_disjoint"]["ungated"]["known_mrr"])
                    )
        if points:
            ax.plot(*np.array(points).T, marker="o", color=COLORS[model])
        else:
            ax.text(0.5, 0.5, "Not completed", transform=ax.transAxes, ha="center")
        ax.set_title(
            LABELS[model] + (" • unprompted" if model == 3 else " • instructed")
        )
        ax.set_xlabel("Documented final-output MRL width")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Strict-source ungated known-sense MRR")
    fig.suptitle("Native final-output curves • separate from contextual token pooling")
    save("cycle-4-mrl", fig)

    fits = json.loads((root / "fit-manifest.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for a, b in PAIRS:
        info = fits[f"absolute-{a}-{b}-50000-0"]["diagnostics"]["cross_covariance"]
        spectrum = np.asarray(info["spectrum"])
        ax.semilogy(
            np.arange(1, len(spectrum) + 1),
            np.maximum(spectrum / spectrum[0], 1e-18),
            label=f"{LABELS[a]} → {LABELS[b]} (rank {info['rank']})",
        )
    ax.set_xlabel("Singular component")
    ax.set_ylabel("Cross-covariance singular value / largest")
    ax.set_title("50k native 1024D fits: width does not imply full effective rank")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    save("cycle-4-spectra", fig)

    high = [m for m in fits.values() if m["kind"] == "highwidth"]
    if high:
        n = max(m["n"] for m in high)
        dimensions = [1536, 2048, 2560]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, (a, b) in zip(axes, [(3, 1), (1, 3)]):
            for kind, color in zip(["pca", "random_projection"], COLORS):
                ax.plot(
                    dimensions,
                    [metric(f"high-{kind}-{a}-{b}-{d}-{n}-0") for d in dimensions],
                    marker="o",
                    color=color,
                    label=kind.replace("_", " "),
                )
            ax.axhline(
                metric(f"highwidth-{a}-{b}-{n}-0"),
                color="black",
                linestyle="--",
                label="native rectangular map",
            )
            ax.set_title(f"{LABELS[a]} → {LABELS[b]}")
            ax.set_ylim(0, 1)
            ax.set_xticks(dimensions)
            ax.set_xlabel("Qwen 4B projection width; BGE retains 1024D")
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("Strict-source ungated MRR")
        axes[1].legend(fontsize=8)
        fig.suptitle(f"Bounded native 2560D track • {n:,} paired mentions • one seed")
        save("cycle-4-highwidth", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, key, policy, title in zip(
        axes,
        ["known_mrr", "sense_balanced_accuracy"],
        ["ungated", "gated"],
        ["Ungated known-sense MRR", "Alias-gated macro sense accuracy"],
    ):
        matrix = np.array(
            [
                [
                    metric(
                        f"native-{a}" if a == b else f"absolute-{a}-{b}-50000-0",
                        key,
                        policy,
                    )
                    for b in range(3)
                ]
                for a in range(3)
            ]
        )
        shown = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{v:.3f}",
                ha="center",
                va="center",
                color="white" if v > 0.6 else "black",
            )
        ax.set_xticks(range(3), LABELS[:3], rotation=20)
        ax.set_yticks(range(3), LABELS[:3])
        ax.set_xlabel("Target inventory")
        ax.set_ylabel("Query encoder")
        ax.set_title(title)
    fig.colorbar(shown, ax=axes, shrink=0.7)
    fig.suptitle(
        "Strict-source final queries • 50k, seed 0 • diagonal: target-native oracle"
    )
    save("cycle-4-transfer", fig)

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    positions = np.arange(6)
    for offset, kind, color in [
        (-0.26, "absolute", COLORS[0]),
        (0, "residual", COLORS[1]),
        (0.26, "hybrid", COLORS[2]),
    ]:
        names = [
            f"absolute-{a}-{b}-50000-0"
            if kind == "absolute"
            else f"residual-centroid-none-{a}-{b}"
            + ("-hybrid" if kind == "hybrid" else "")
            for a, b in PAIRS
        ]
        ax.bar(
            positions + offset,
            [metric(n, "sense_balanced_accuracy", "gated") for n in names],
            0.25,
            label=kind,
            color=color,
        )
    ax.set_xticks(positions, [f"{a} → {b}" for a, b in PAIRS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro sense-balanced accuracy")
    ax.set_xlabel("0: Qwen 0.6B · 1: BGE-M3 · 2: Mixedbread")
    ax.legend()
    ax.set_title(
        "Strict-source centroid/raw residual ablation • hybrid weight selected on development"
    )
    save("cycle-4-residuals", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    no_unknown_predictions = []
    for m in range(4):
        if f"native-{m}" not in methods:
            continue
        branch = methods[f"native-{m}"]["metrics"]["source_disjoint"]["gated"]
        value = branch["open_set"]
        label = LABELS[m] + (" (512 calibration cases)" if m == 3 else "")
        if value["unknown_precision"] is not None:
            axes[0].scatter(
                value["unknown_recall"],
                value["unknown_precision"],
                s=65,
                color=COLORS[m],
                label=label,
            )
        else:
            no_unknown_predictions.append(LABELS[m])
        points = sorted(
            (r["known_commitment_coverage"], r["selective_error"])
            for r in value["risk_coverage"]
            if r["selective_error"] is not None
        )
        if points:
            axes[1].plot(*np.array(points).T, marker="o", color=COLORS[m], label=label)
    if no_unknown_predictions:
        axes[0].text(
            0.04,
            0.08,
            "No unknown predictions (precision undefined):\n"
            + ", ".join(no_unknown_predictions),
            transform=axes[0].transAxes,
            fontsize=8,
        )
    axes[0].axhline(0.8, color="black", linestyle="--")
    axes[0].axvline(0.7, color="black", linestyle="--")
    axes[0].set_xlabel("Unknown recall")
    axes[0].set_ylabel("Unknown precision")
    axes[0].set_title("Development-selected unknown decisions")
    axes[1].axhline(0.05, color="black", linestyle="--")
    axes[1].axvline(0.2, color="black", linestyle="--")
    axes[1].set_xlabel("Known commitment coverage")
    axes[1].set_ylabel("Selective error")
    axes[1].set_title("Threshold sweep; zero coverage is not success")
    for ax in axes:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Strict-source open-set evaluation • native selected representations • dashed: locked targets"
    )
    save("cycle-4-open-set", fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", sharey=True)
    stages = [
        "clue",
        "corroboration",
        "repeat",
        "correction",
        "negation",
        "modality",
        "unknown",
    ]
    for m, ax in enumerate(axes):
        incremental = json.loads((root / f"incremental-{m}.json").read_text())
        for color, name in zip(
            COLORS, ["snapshot", "clue", "automatic", "displacement", "hybrid"]
        ):
            values = incremental["methods"][name]
            if "stages" not in values:
                continue
            label = "gold clue/retraction" if name == "clue" else name
            ax.plot(
                range(len(stages)),
                [values["stages"][stage]["accuracy"] for stage in stages],
                marker=".",
                color=color,
                label=label,
            )
        ax.set_xticks(range(len(stages)), stages, rotation=55, ha="right")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(LABELS[m])
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Accuracy (8 authored trials per stage)")
    axes[2].legend(fontsize=7)
    fig.suptitle(
        "Authored incremental diagnostic • four held-out expressions • not natural-dialogue generalization"
    )
    save("cycle-4-incremental", fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--output", default="docs/semantic-perception/figures")
    args = p.parse_args()
    run(args.root, args.output)
