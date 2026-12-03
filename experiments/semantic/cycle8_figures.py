"""Standalone scientific figures with explicit estimands and adjusted intervals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_data import read

NAMES = ("Qwen", "BGE", "Mixedbread")
COLORS = ("#2563a6", "#b44b25", "#338164")


def envelope(value):
    groups = [
        v["adjusted"] for v in value["groups"].values() if v["adjusted"] is not None
    ]
    return min(g[0] for g in groups), max(g[1] for g in groups)


def interval(ax, value, y, color, label=None, multiplier=1):
    lo, hi = envelope(value)
    ax.hlines(y, multiplier * lo, multiplier * hi, color=color, linewidth=2)
    ax.plot(
        multiplier * value["estimate"], y, "o", color=color, label=label, markersize=5
    )


def write(fig, name, files):
    fig.tight_layout()
    base = Path("docs/semantic-perception") / ("cycle-8-" + name)
    for extension in ("png", "svg", "pdf"):
        path = base.with_suffix("." + extension)
        fig.savefig(path, dpi=180, metadata={"Creator": "Cycle 8 research"})
        if extension == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
        files[str(path)] = sha(path)
    plt.close(fig)


def main(root=".semantic/cycle-8"):
    root = Path(root)
    retrieval, width, extraction = (
        read(name, root)
        for name in ("retrieval-results", "width-results", "extraction-results")
    )
    files = {}
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = []
    for i, (direction, v) in enumerate(retrieval["directions"].items()):
        a, b = map(int, direction.split("-"))
        labels.append(NAMES[a] + " → " + NAMES[b])
        for offset, kind, color in (
            (-0.13, "frozen", COLORS[0]),
            (0.13, "metric", COLORS[1]),
        ):
            interval(
                axes[0],
                v[kind]["gain"],
                i + offset,
                color,
                ("metric/map" if kind == "metric" else kind) if i == 0 else None,
            )
            interval(axes[1], v[kind]["native_noninferiority"], i + offset, color)
    for ax in axes:
        ax.set_yticks(range(6), labels)
        ax.axvline(0, color="#555", linewidth=0.8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    axes[0].axvline(0.03, color="#555", linestyle="--", linewidth=0.8)
    axes[0].set(
        title="H1: gain over matched unconditioned map",
        xlabel="Global MRR difference (point; +.03 gain target)",
    )
    axes[1].axvline(-0.05, color="#555", linestyle="--", linewidth=0.8)
    axes[1].set(
        title="Target-native noninferiority",
        xlabel="Global MRR difference (−.05 margin)",
    )
    axes[0].legend(loc="best")
    fig.suptitle(
        "Fresh FEWS · three-seed means · adjusted document/expression envelope, family 6",
        fontsize=11,
    )
    write(fig, "transfer-uncertainty", files)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    live = read("student-live-cost", root)
    for m in range(3):
        value = retrieval["students"][str(m)]
        interval(axes[0], value["teacher_noninferiority"], m, COLORS[m])
        recall = value["recall20"]
        lo, hi = recall["conservative_envelope"]
        axes[1].hlines(m, lo, hi, color=COLORS[m], linewidth=2)
        axes[1].plot(recall["value"], m, "o", color=COLORS[m])
        interval(
            axes[2],
            live["methods"][f"student-{m}"]["paired_cost_saving"],
            m,
            COLORS[m],
            multiplier=100,
        )
    for ax in axes:
        ax.set_yticks(range(3), NAMES)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    axes[0].axvline(-0.05, color="#555", linestyle="--")
    axes[0].set(
        title="Student versus three-encoder teacher",
        xlabel="Global MRR difference; −.05 margin",
    )
    axes[1].axvline(0.95, color="#555", linestyle="--")
    axes[1].set(title="Global Recall@20", xlabel="Conservative grouped/Wilson envelope")
    axes[2].axvline(25, color="#555", linestyle="--")
    axes[2].set(
        title="Direct measured query cost saving",
        xlabel="Encoding + adapter + exact search (%)",
    )
    fig.suptitle(
        "H2 · selected three-seed quality; seed-0 direct latency · family 3 adjusted bounds",
        fontsize=11,
    )
    write(fig, "student-quality-cost", files)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    policies = ("conditional", "fixed-256", "global", "random")
    methods = width["models"]["1"]["methods"]
    for i, name in enumerate(policies):
        value = methods[name]
        interval(
            axes[0],
            value["mrr_comparison"],
            i - 0.12,
            COLORS[0],
            "Global MRR" if i == 0 else None,
        )
        interval(
            axes[0],
            value["macro_comparison"],
            i + 0.12,
            COLORS[1],
            "Lexical macro" if i == 0 else None,
        )
        interval(
            axes[1],
            value["cost"]["paired_saving_interval"],
            i,
            COLORS[0],
            multiplier=100,
        )
        axes[2].plot(
            100 * value["end_to_end"]["estimated_total_saving"], i, "s", color=COLORS[2]
        )
    for ax in axes:
        ax.set_yticks(
            range(4),
            [f"{name} ({methods[name]['mean_width']:.0f}D)" for name in policies],
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    axes[0].axvline(-0.01, color="#555", linestyle="--")
    axes[0].set(
        title="Quality versus full native BGE",
        xlabel="Difference; −.01 noninferiority margin",
    )
    axes[0].legend()
    axes[1].axvline(25, color="#555", linestyle="--")
    axes[1].set(
        title="Measured retrieval + transform",
        xlabel="Total cost saving (%) · adjusted interval",
    )
    axes[2].axvline(0, color="#555", linewidth=0.8)
    axes[2].set(
        title="Modeled encoder-inclusive saving",
        xlabel="Sum of measured components (%) · point only",
    )
    fig.suptitle(
        "H3 · frozen BGE PSD geometry · family 4 adjusted bounds\nPassing policies retain 1024D; modeled total is not direct latency",
        fontsize=11,
    )
    write(fig, "width-quality-cost", files)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    arms = ("conservative", "parser", "coref", "unconstrained", "constrained", "gold")
    for i, arm in enumerate(arms):
        v = extraction["cells"][arm + "/final"]
        for ax, point, bounds in (
            (
                axes[0],
                v["schema_validity"],
                v["document_bootstrap"]["schema_validity_adjusted"],
            ),
            (
                axes[1],
                v["relation_f1"],
                v["document_bootstrap"]["relation_f1_adjusted"],
            ),
        ):
            ax.hlines(i, *bounds, color=COLORS[0], linewidth=2)
            ax.plot(point, i, "o", color=COLORS[0])
    for ax in axes:
        ax.set_yticks(range(6), arms)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.grid(axis="x", alpha=0.15)
    axes[0].set(title="Structural validity", xlabel="Valid output fraction")
    axes[1].set(
        title="Independent typed-relation matches",
        xlabel="Micro relation F1; all annotated predicates",
    )
    fig.suptitle(
        "Re-DocRED · 256 final documents · family 6 document-bootstrap intervals\nGold is an oracle; coref emits links only. Missing lexical/scope gold blocks H4.",
        fontsize=11,
    )
    write(fig, "extraction-validity-quality", files)
    save(
        "docs/semantic-perception/cycle-8-figures.json",
        dict(
            files=files,
            scope="Standalone figures; adjusted uncertainty shown explicitly; modeled costs labeled separately",
        ),
    )


if __name__ == "__main__":
    main()
