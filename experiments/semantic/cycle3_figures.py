"""Standalone research figures and text-free failure census from locked results."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from perception.contracts import UNKNOWN

from .cycle3 import DIMENSIONS, PAIRS, SIZES, save
from .cycle3_extract import VIEWS, load_rows
from .cycle3_metrics import probabilities, targets

NAMES = ["BERT", "RoBERTa", "MPNet"]


def figures(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    report = json.loads((root / "report.json").read_text())
    lock = json.loads((root / "selection-lock.json").read_text())
    plt.rcParams.update(
        {
            "font.size": 9,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def finish(fig, name):
        fig.tight_layout()
        svg = destination / ("cycle-3-" + name + ".svg")
        fig.savefig(
            svg,
            metadata={"Date": None},
            bbox_inches="tight",
        )
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
        preview = root / "figure-previews"
        preview.mkdir(exist_ok=True)
        fig.savefig(preview / (name + ".png"), dpi=120, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (a, b) in zip(axes.flat, PAIRS):
        cells = lock["tables"][f"{a}->{b}"]
        matrix = np.array(
            [
                [cells[f"{i},{j}"]["ungated"]["known_mrr"] for j in range(10)]
                for i in range(10)
            ]
        )
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"{NAMES[a]} → {NAMES[b]} (development)")
        labels = [f"{l}{'m' if p == 'mean' else 'f'}" for l, p in VIEWS[:10]]
        ax.set_xticks(range(10), labels, rotation=90)
        ax.set_yticks(range(10), labels)
        ax.set_xlabel("Target layer / pooling")
        ax.set_ylabel("Source layer / pooling")
        fig.colorbar(im, ax=ax, label="MRR")
    finish(fig, "layers")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (a, b) in zip(axes.flat, PAIRS):
        curves = sorted(
            [
                c
                for c in report["curves"]
                if c["seed"] == 0
                and c["n"] == report["primary_n"]
                and c["pair"] == [a, b]
            ],
            key=lambda c: c["dimension"],
        )
        x = [c["dimension"] for c in curves]
        v = [c["mrr_vs_target_native"]["difference"] for c in curves]
        ax.plot(x, v, "o-")
        ax.fill_between(
            x,
            [c["mrr_vs_target_native"]["low"] for c in curves],
            [c["mrr_vs_target_native"]["high"] for c in curves],
            alpha=0.2,
        )
        ax.axhline(0, color="black", linestyle="--", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMENSIONS, [str(d) for d in DIMENSIONS], rotation=45)
        ax.set_title(f"{NAMES[a]} → {NAMES[b]}")
        ax.set_xlabel("Dimensions")
        ax.set_ylabel("MRR minus target native")
    fig.suptitle(
        "50k training, seed 0; paired document bootstrap 95% intervals", y=1.02
    )
    finish(fig, "dimensions")
    fig, ax = plt.subplots(figsize=(8, 4))
    for dim in DIMENSIONS:
        values = [
            np.mean(
                [
                    c["ungated"]["known_mrr"]
                    for c in report["curves"]
                    if c["dimension"] == dim and c["n"] == n
                ]
            )
            for n in SIZES
        ]
        ax.plot(SIZES, values, "o-", label=str(dim))
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
    ax.set_xlabel("Training mention count")
    ax.set_ylabel("Mean known-sense MRR")
    ax.set_title("Descriptive means across six directions and three grouped seeds")
    ax.legend(title="Dimensions", ncol=2)
    finish(fig, "samples")
    fig, ax = plt.subplots(figsize=(7, 4))
    curves = sorted(
        [
            c
            for c in report["curves"]
            if c["seed"] == 0 and c["n"] == report["primary_n"] and c["pair"] == [0, 1]
        ],
        key=lambda c: c["dimension"],
    )
    for model in range(3):
        ax.plot(
            DIMENSIONS,
            [c["energy"][model]["heldout"] for c in curves],
            "o-",
            label=NAMES[model] + " held-out",
        )
        ax.plot(
            DIMENSIONS,
            [c["energy"][model]["training"] for c in curves],
            "--",
            alpha=0.5,
            label=NAMES[model] + " training",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMENSIONS, [str(d) for d in DIMENSIONS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Centered energy retained")
    ax.set_xlabel("Dimensions")
    ax.legend(fontsize=8)
    finish(fig, "energy")
    fig, ax = plt.subplots(figsize=(5, 4))
    matrix = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            matrix[a, b] = report["methods"][
                f"native-{a}" if a == b else f"transfer-d768-{a}-{b}"
            ]["policies"]["ungated"]["retrieval"]["known_mrr"]
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    for a in range(3):
        for b in range(3):
            ax.text(
                b,
                a,
                f"{matrix[a, b]:.3f}",
                ha="center",
                va="center",
                color="white" if matrix[a, b] < 0.5 else "black",
            )
    ax.set_xticks(range(3), NAMES)
    ax.set_yticks(range(3), NAMES)
    ax.set_xlabel("Memory encoder")
    ax.set_ylabel("Query encoder")
    ax.set_title("MRR: native diagonal, full-width transfer off-diagonal")
    fig.colorbar(im, ax=ax)
    finish(fig, "transfer")
    fig, ax = plt.subplots(figsize=(8, 4))
    paths = report["paths"]
    d = [p["paired_mrr"]["difference"] for p in paths]
    error = np.array(
        [
            [v - p["paired_mrr"]["low"] for v, p in zip(d, paths)],
            [p["paired_mrr"]["high"] - v for v, p in zip(d, paths)],
        ]
    )
    ax.errorbar(range(6), d, yerr=error, fmt="o", capsize=4)
    ax.axhline(0, color="black", ls="--")
    ax.set_xticks(
        range(6),
        [f"{NAMES[p['source']]}→{NAMES[p['target']]}" for p in paths],
        rotation=20,
    )
    ax.set_ylabel("Two-hop minus direct MRR")
    ax.set_title("Paired document bootstrap 95% intervals")
    finish(fig, "paths")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    names = (
        [f"native-{i}" for i in range(3)]
        + [f"transfer-d768-{a}-{b}" for a, b in PAIRS]
        + ["native-fusion"]
    )
    for name in names:
        risk = report["methods"][name]["policies"]["ungated"]["probability"][
            "risk_coverage"
        ]
        axes[0].plot(
            [r["coverage"] for r in risk if r["risk"] is not None],
            [r["risk"] for r in risk if r["risk"] is not None],
            ".-",
            label=name,
        )
    axes[0].set_xlabel("Known commitment coverage")
    axes[0].set_ylabel("Risk among commitments")
    axes[0].set_title("Fixed confidence thresholds")
    axes[0].legend(fontsize=6)
    x = np.arange(len(names))
    metrics = [
        report["methods"][n]["policies"]["ungated"]["probability"] for n in names
    ]
    axes[1].bar(
        x - 0.2, [m["unknown_recall"] for m in metrics], 0.4, label="Unknown recall"
    )
    axes[1].bar(
        x + 0.2,
        [m["confident_false_grounding_rate"] for m in metrics],
        0.4,
        label="Confident false grounding",
    )
    axes[1].set_xticks(x, names, rotation=90)
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    finish(fig, "open-set")
    fig, ax = plt.subplots(figsize=(7, 4))
    for a, b in PAIRS:
        with np.load(root / f"spectra-{a}-{b}.npz") as spectrum:
            singular = spectrum["cross_covariance"]
            ax.semilogy(
                np.arange(1, len(singular) + 1),
                np.maximum(singular / singular[0], 1e-18),
                label=f"{NAMES[a]}→{NAMES[b]}",
            )
    ax.set_xlabel("Singular component")
    ax.set_ylabel("Cross-covariance singular value / maximum")
    ax.legend(fontsize=8)
    finish(fig, "spectrum")
    rows, inventory = load_rows(root)
    query = [r for r in rows if r["split"] != "train"]
    ids = [i for i, r in enumerate(query) if r["split"] == "evaluation"]
    final = [query[i] for i in ids]
    y = targets(final, inventory)
    labels = [r["id"] for r in inventory] + [UNKNOWN]
    census = {}
    for name in names:
        scores = np.load(root / "scores" / (name + ".npy"), mmap_mode="r")[ids]
        calibration = report["methods"][name]["policies"]["ungated"]["calibration"]
        probability = probabilities(
            scores, final, inventory, calibration, calibration["identity"]
        )
        pred = probability.argmax(1)
        counts = Counter()
        examples = []
        for i, row in enumerate(final):
            predicted = labels[pred[i]]
            gold = row["target"]
            category = (
                "correct"
                if pred[i] == y[i]
                else "unknown_false_grounding"
                if gold == UNKNOWN
                else "known_abstention"
                if predicted == UNKNOWN
                else "wrong_sense_same_alias"
                if predicted in row["candidate_ids"]
                else "wrong_lexical_concept"
            )
            counts[category] += 1
            if category != "correct" and len(examples) < 12:
                examples.append(
                    {
                        "observation_id": row["id"],
                        "gold": gold,
                        "predicted": predicted,
                        "confidence": float(probability[i, pred[i]]),
                        "category": category,
                        "tracks": row["tracks"],
                    }
                )
        census[name] = {
            "counts": dict(counts),
            "examples_without_corpus_text": examples,
        }
    save(root / "failure-census.json", census)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    parser.add_argument("--destination", default="docs/semantic-perception/figures")
    args = parser.parse_args()
    figures(args.root, args.destination)
