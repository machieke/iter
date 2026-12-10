"""Export measured Cycle 10 diagnostics and scientific figures, without new fitting."""

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle10_common import interval

ROOT = Path(".semantic/cycle-10")
DOCS = Path("docs/semantic-perception")


def read(name):
    return json.loads((ROOT / name).read_text())


def export():
    graph = read("graph-final/results.json")
    relation = read("relations-final/results.json")
    alignment = {n: read(f"alignment-final-{n}/results.json") for n in (1000, 5000)}
    cost = read("neural-cost-final/results.json")
    scenarios = read("fresh-scenarios/results.json")
    reasoning = read("reasoning/results.json")
    validation = read("validation/validation.json")
    # Public component receipts omit private source text and large per-stage data.
    compact_graph = dict(graph)
    compact_graph["records"] = [
        {k: v for k, v in r.items() if k != "stages"} for r in graph["records"]
    ]
    save(DOCS / "cycle-10-component-results.json", compact_graph)
    for source, dest in [
        ("relations-final/results.json", "relation-results"),
        ("chunk-final/results.json", "chunk-results"),
        ("coreference-final/results.json", "coreference-results"),
        ("fresh-main/receipt.json", "agent-receipt"),
        ("fresh-scenarios/results.json", "scenarios"),
        ("reasoning/results.json", "reasoning-results"),
        ("validation/validation.json", "validation"),
        ("fresh-numeric-verification.json", "numeric-verification"),
        ("main-restart/restart-receipt.json", "main-restart-receipt"),
        ("annotation-audit/results.json", "annotation-audit"),
    ]:
        save(DOCS / ("cycle-10-" + dest + ".json"), read(source))
    for n, value in alignment.items():
        save(DOCS / f"cycle-10-alignment-{n}-results.json", value)
    save(DOCS / "cycle-10-neural-results.json", cost)
    if (ROOT / "fresh-inference-verification.json").exists():
        save(
            DOCS / "cycle-10-inference-verification.json",
            read("fresh-inference-verification.json"),
        )
    comparisons = {}
    for key in ("contextual", "isolated", "batched"):
        comparisons[key] = {
            field: sum(r[key][field] for r in cost["records"])
            for field in ("forward_calls", "encoded_sequences", "tokens", "seconds")
        }
    quality = dict(
        eligible=sum(r["annotated_pairs"] for r in cost["records"]),
        contextual_correct=sum(r["contextual_correct"] for r in cost["records"]),
        isolated_correct=sum(r["isolated_correct"] for r in cost["records"]),
        interval=interval(
            [
                (r["contextual_correct"] - r["isolated_correct"])
                / max(1, r["annotated_pairs"])
                for r in cost["records"]
            ]
        ),
    )
    schedules = {}
    for name, value in scenarios["scheduling"].items():
        trace = value["trace"]
        first = next((x for x in trace if x["task_path_recall"] == 1), None)
        schedules[name] = dict(
            operations_to_all_queries=first["operations"] if first else None,
            seconds_to_all_queries=first["worker_seconds"] if first else None,
            total_operations=trace[-1]["operations"],
            total_seconds=trace[-1]["worker_seconds"],
            completed_messages=value["messages"],
        )
    contrasts = graph["contrasts"]
    coref = contrasts["coreference"]["coreference"]
    native_gain = (
        graph["summary"]["coreference"]["metrics"]["coreference"]["macro_f1"]
        - graph["summary"]["baseline"]["metrics"]["coreference"]["macro_f1"]
    )
    relation_rows = [
        r
        for r in relation["records"]
        if r["model"] == "linear" and r["endpoints"] == "ranked"
    ]
    relation_ci = interval([r["relation"]["f1"] for r in relation_rows])
    full_block = "BLOCKED_ANNOTATION"
    gates = dict(
        native_engineering="PASS",
        ordinary_main_loop="PASS",
        correction_restart_rebuild="PASS",
        contextual_graph_f1=full_block,
        independent_downstream_query_accuracy=full_block,
        coreference_component="PASS"
        if native_gain >= 0.05 and coref.get("lower", -1) > 0
        else "FAIL",
        automatic_relation_component="PASS"
        if relation_ci["mean"] >= 0.05 and relation_ci.get("lower", -1) > 0
        else "FAIL",
        provisional_reuse_independent=full_block,
        exact_replay="PASS_FIXTURES",
        late_chunking_cost="PASS_FEWER_FORWARDS",
        late_chunking_quality="INCONCLUSIVE_SMALL_COMPONENT_COHORT",
        atom_transfer=alignment[5000]["contrasts"]["atom-procrustes"]["gate"],
        relation_transfer=alignment[5000]["contrasts"]["relation-spectral"]["gate"],
        attention="FAIL_OPERATION_SAVING_IN_AUTHORED_COHORT",
        pln_independent_utility=full_block,
        calibration="UNAVAILABLE",
        persistent_concept_transfer="UNAVAILABLE",
        local_pretrained_coreference="UNAVAILABLE",
        high_dimensional_expansion="NOT_ADMITTED",
    )
    counts = dict(
        native_graph_cells=len(graph["records"]),
        native_graph_failed_inputs=sum(bool(r["failure"]) for r in graph["records"]),
        graph_sources=len({r["id"] for r in graph["records"]}),
        relation_cells=len(relation["records"]),
        coreference_oracle_cells=len(read("coreference-final/results.json")["records"]),
        chunk_cells=len(read("chunk-final/results.json")["records"]),
        transfer_treatment_cells=sum(len(v["results"]) for v in alignment.values()),
        neural_cost_documents=len(cost["records"]),
    )
    result = dict(
        gates=gates,
        cells=counts,
        late_chunking=comparisons,
        late_chunking_quality=quality,
        scheduling=schedules,
        coreference_gain=coref,
        relation_gain_over_zero_native_mapping=relation_ci,
        full_graph_annotation=dict(
            messages=0, target_messages=200, sequences=0, target_sequences=100
        ),
        rare_error_uncertainty=dict(
            sender_isolation=dict(
                observed_errors=0,
                authored_cases=1,
                wilson_95_upper=3.841458820694124 / (1 + 3.841458820694124),
            ),
            interpretation="Illustrative one-case bound conditional on IID; authored fixtures are not a population sample or independent annotation",
        ),
        calibration="No normalized posterior was fitted; exact state/score drift replaces posterior claims",
        annotation_integrity="Frozen primary results retained; post-final audit found 23 repeated annotation entries and one source with overlapping entity membership. Unique-occurrence sensitivity results are separate.",
    )
    save(DOCS / "cycle-10-cell-registry.json", result)
    lines = [
        "# Cycle 10 work packages and environment",
        "",
        "| WP | Completion and remaining limit |",
        "|---|---|",
        "| 01 baseline/preregistration | 245 baseline tests and channel/worker receipt reproduced; protocol and exact locks committed before final labels |",
        "| 02 ordinary cognition | Native contextual transformation, tools and bounded refinement exercised by actual main loop |",
        "| 03 chunks | Syntax, hierarchy, ranking, redundancy and fixed windows at 32/64/96; exact offsets and nesting; full semantic coverage gold unavailable |",
        "| 04 recognition/reuse | Native aliases/views/graph candidates, UNKNOWN, source-aware links; lexical/native/graph/fused antecedent retrieval diagnostics; no scalable native index claim |",
        "| 05 provisional discovery | Scoped concepts/predicates, no/always/alias/contextual controls, occurrence lifecycle and withdrawal; independent concept false-merge/split gate blocked |",
        "| 06 relation representations | Shared-context 398-feature ordered pairs, prototypes/linear positive-only supervision, native proposals, gold/automatic endpoints; end-to-end relation gate fails |",
        "| 07 coreference | Contextual component gain passes; low precision; gold mention/referent/candidate oracles and no-link controls; pretrained local resolver unavailable |",
        "| 08 predicate grounding | Explicit narrow P127/P3373 direction/role mapping, scoped native expressions and inert input; mapping coverage remains narrow |",
        "| 09 rotations | Exact independent BGE/mxbai contracts, separate atom/relation maps at 1k/5k, native/identity/Procrustes/ridge/spectral/shuffled/random; selected maps fail noninferiority |",
        "| 10 attention | Native bounded activation, existing worker integration and persistent fairness cursor; no operation saving over FIFO in authored workload |",
        "| 11 PLN | Actual pinned PLN versus lookup/rules, nonneutral authored truth, withdrawal/rebuild; independent inference utility blocked |",
        "| 12 main loop | Real 18-cycle loop plus 2-cycle process restart, local mock transport, original text, sender isolation, exact native recovery; no live generative-quality claim |",
        "| 13 evaluation | 48 final sources, all failed/missed denominators, adjusted source bootstrap; full graph/query labels 0/200 messages and 0/100 sequences; calibration unavailable |",
        "| 14 reproducibility/publication | Fresh 271-test suite, corpus hashes, selected refits, cache-disabled inference, native traces and artifact/resource census; final fork SHA verification follows report commit |",
        "",
        "## Reused environment",
        "",
        f"Worker/research interpreter: `{validation['python']}`.",
        "",
        f"Actual system agent: `{' '.join(validation['system_agent']['python'].split())}`, OpenAI client `{validation['system_agent']['openai']}` (loopback fixture only).",
        "",
        f"Native runtime: `{validation['swipl']}`; PeTTa `{validation['runtime_revision']}`, clean checkout `{validation['runtime_clean']}`.",
        "",
        "| Package | Installed version |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in validation["packages"].items()]
    lines += [
        "",
        "The fresh checkout reused these installed dependencies and verified local weights; no environment rebuild or fresh model download is claimed.",
        "",
    ]
    (DOCS / "cycle-10-package-matrix.md").write_text("\n".join(lines))
    figures(graph, relation, alignment, comparisons, schedules)
    print(json.dumps(result, indent=2))


def figures(graph, relation, alignment, cost, schedules):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def savefig(fig, name):
        fig.tight_layout()
        for extension in ("png", "svg", "pdf"):
            fig.savefig(DOCS / (name + "." + extension), bbox_inches="tight")
        path = DOCS / (name + ".svg")
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    arms = ["baseline", "chunking", "coreference"]
    for ax, key, title in zip(
        axes[:2],
        ["span", "coreference"],
        ["Exact mention spans", "End-to-end coreference pairs"],
    ):
        ax.bar(
            ["Cycle 9\nbudget 64", "Ranked\nchunks", "Contextual\nlinks"],
            [graph["summary"][a]["metrics"][key]["macro_f1"] for a in arms],
            color=["#667080", "#4686c4", "#2b9e82"],
        )
        ax.set_title(title)
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1)
    axes[2].bar(
        ["Gold endpoints", "Automatic endpoints"],
        [
            relation["summary"]["gold-linear"]["macro_f1"],
            relation["summary"]["ranked-linear"]["macro_f1"],
        ],
        color=["#4686c4", "#2b9e82"],
    )
    axes[2].set_title("Relation proposals, annotation-relative")
    axes[2].set_ylabel("Macro F1")
    axes[2].set_ylim(0, 1)
    fig.suptitle(
        "48 held-out sources · component diagnostics, not full contextual gold", y=1.04
    )
    savefig(fig, "cycle-10-component-quality")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, space in zip(axes, ["atom", "relation"]):
        names = [
            "target-native",
            "procrustes",
            "ridge",
            "spectral",
            "shuffled",
            "random",
        ]
        x = np.arange(len(names))
        width = 0.36
        for offset, n, color in [
            (-width / 2, 1000, "#4686c4"),
            (width / 2, 5000, "#2b9e82"),
        ]:
            ax.bar(
                x + offset,
                [alignment[n]["results"][space + "-" + k]["mrr"] for k in names],
                width,
                label=f"{n:,} matched pairs",
                color=color,
            )
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("MRR")
        ax.set_title(space.title() + " candidate retrieval")
        ax.legend(fontsize=8)
    savefig(fig, "cycle-10-transfer-quality")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    names = ["isolated", "batched", "contextual"]
    axes[0].bar(
        ["Isolated", "Batch 8", "Contextual"],
        [cost[k]["forward_calls"] for k in names],
        color=["#667080", "#4686c4", "#2b9e82"],
    )
    axes[0].set_ylabel("Actual forwards")
    axes[0].set_title("Matched relation pools, 16 documents")
    names = ["fifo", "local", "graph", "oracle"]
    axes[1].bar(
        names,
        [schedules[k]["operations_to_all_queries"] for k in names],
        color=["#667080", "#4686c4", "#2b9e82", "#c78c42"],
    )
    axes[1].set_ylabel("Stage operations")
    axes[1].set_title("All authored task queries answered")
    savefig(fig, "cycle-10-cost-quality")


if __name__ == "__main__":
    export()
