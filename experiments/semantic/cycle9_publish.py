"""Summarize frozen Cycle 9 results and publish small, source-safe artifacts."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from perception.atomspace import AtomSpace, canonical
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_evaluate import prf, sets


def run(root, runtime):
    root = Path(root)
    docs = Path("docs/semantic-perception")
    component = json.loads((root / "component-final-1/results.json").read_text())
    neural = json.loads((root / "neural-final-1/results.json").read_text())
    scenarios = json.loads((root / "fresh-scenarios/results.json").read_text())
    agent = json.loads((root / "fresh-agent-2/receipt.json").read_text())
    audit = json.loads((root / "fresh-runtime-audit-2/validation.json").read_text())
    original = json.loads((root / "component-data-lock.json").read_text())
    rebuilt = json.loads((root / "fresh-corpus-2/component-data-lock.json").read_text())
    assert original["artifacts"] == rebuilt["artifacts"]
    jobs = {
        p.stem: json.loads(p.read_text())
        for p in (root / "jobs").glob("*.json")
        if not p.name.endswith(".lease.json")
    }
    for name in (
        "component-final-1",
        "contextual-neural-final-1",
        "fresh-full-regression-2",
        "fresh-agent-channel-2",
        "fresh-executable-scenarios",
        "fresh-source-runtime-audit-2",
        "fresh-corpus-rebuild-2",
        "fresh-neural-verification",
    ):
        assert jobs[name]["status"] == "COMPLETED", name
    # Compare complete actual native graphs, including all typed vector identities and scores.
    graphs = []
    for folder in ("neural-verification-1", "fresh-neural"):
        with AtomSpace(root / folder / "actual-view-store", runtime) as space:
            graphs.append(sorted(space.atoms(), key=canonical))
    assert graphs[0] == graphs[1]
    arrays = [
        np.load(root / folder / "control-vectors.npz", allow_pickle=False)
        for folder in ("neural-verification-1", "fresh-neural")
    ]
    replay_error = max(
        float(np.max(np.abs(arrays[0][k] - arrays[1][k]))) for k in arrays[0].files
    )
    assert replay_error <= 1e-10
    for a in arrays:
        a.close()
    public_component = {k: v for k, v in component.items() if k != "rows"}
    public_component["rows"] = [
        {k: r[k] for k in ("id", "arm", "metrics", "failure")}
        for r in component["rows"]
    ]
    public_component["scope"] = (
        "Entity-span/coreference/relation components, not complete contextual graph gold"
    )
    save(docs / "cycle-9-component-results.json", public_component)
    aggregates = {}
    for arm in ("A", "B", "C", "C-batch8", "D", "E"):
        values = [row["arms"][arm] for row in neural["rows"]]
        aggregates[arm] = dict(
            documents=len(values),
            failed=sum(v["status"] != "PASS" for v in values),
            forward_calls=sum(v.get("forward_calls", 0) for v in values),
            encoded_sequences=sum(v.get("encoded_sequences", 0) for v in values),
            tokens=sum(v.get("tokens", 0) for v in values),
            seconds=sum(v.get("seconds", 0) for v in values),
        )
    for arm in ("F", "G"):
        aggregates[arm] = dict(
            standalone_representation_cost=aggregates["E"],
            additional_query_forwards=0,
            exact_E_values_reused=True,
        )
    labels_path = root / "component-final-labels.json"
    labels_path.chmod(0o600)
    try:
        labels = json.loads(labels_path.read_text())
    finally:
        labels_path.chmod(0)
    boundaries = {}
    for control in ("sentence_control", "embedding_boundary_control"):
        rows = []
        for row in neural["rows"]:
            gold = sets(labels[row["id"]])[0]
            prediction = {tuple(s) for s in row[control]["intervals"]}
            rows.append(dict(id=row["id"], **prf(prediction, gold)))
        boundaries[control] = dict(
            rows=rows,
            macro_f1=float(np.mean([r["f1"] for r in rows])),
            groups=len(rows),
            status="INCONCLUSIVE: 16 groups below the preregistered 20-observation minimum",
            scope="Fixed secondary boundary proposals; no independent full semantic graph claim",
        )
    public_neural = dict(
        documents=neural["documents"],
        aggregates=aggregates,
        actual_forward_calls=neural["actual_forward_calls"],
        actual_encoded_sequences=neural["actual_encoded_sequences"],
        actual_tokens=neural["actual_tokens"],
        model_load_seconds=neural["model_load_seconds"],
        controls=neural["controls"],
        boundaries=boundaries,
        graph_noninferiority_gate="BLOCKED_ANNOTATION",
        latency_scope="Measured CPU jobs, sometimes concurrent with validation; fixed arm order; not isolated production throughput",
        rows=[
            dict(
                id=r["id"],
                spans=r["spans"],
                contextual_vs_isolated_mean_cosine=r.get(
                    "contextual_vs_isolated_mean_cosine"
                ),
                isolated_padding_max_abs=r.get("isolated_padding_max_abs"),
                costs={
                    a: {
                        k: v
                        for k, v in r["arms"][a].items()
                        if k
                        in {
                            "status",
                            "forward_calls",
                            "encoded_sequences",
                            "tokens",
                            "seconds",
                            "window_count",
                            "source_tokens",
                            "truncated_tokens",
                            "pooling_token_work",
                            "prefix_token_work",
                        }
                    }
                    for a in ("A", "B", "C", "C-batch8", "D", "E")
                },
            )
            for r in neural["rows"]
        ],
    )
    save(docs / "cycle-9-neural-results.json", public_neural)
    save(docs / "cycle-9-scenarios.json", scenarios)
    save(docs / "cycle-9-agent-receipt.json", agent)
    validation = dict(
        audit=audit,
        fresh_checkout=json.loads((root / "fresh-checkout.json").read_text()),
        baseline_tests=224,
        final_fresh_tests=245,
        full_suite_log_sha256=sha(root / "jobs/fresh-full-regression-2.log"),
        fresh_full_suite_receipt=jobs["fresh-full-regression-2"],
        fresh_agent_receipt=jobs["fresh-agent-channel-2"],
        corpus_artifact_hashes_identical=True,
        corpus_hashes=original["artifacts"],
        actual_neural_graphs_exact=True,
        actual_neural_graph_atoms=len(graphs[0]),
        cache_disabled_control_max_abs=replay_error,
        native_vector_score_replay_drift=0.0,
        posterior_replay_drift="NOT_APPLICABLE: no calibrated posterior emitted",
        cache_disabled_inference_receipt=jobs["fresh-neural-verification"],
        resource_scope="Existing pinned environment/assets reused; code checkout isolated; fresh graph outputs and new encoder forwards",
        unexpected_failed_jobs={
            name: dict(
                status=v["status"],
                exit_code=v.get("exit_code"),
                log_sha256=sha(root / "jobs" / (name + ".log")),
            )
            for name, v in jobs.items()
            if v["status"] == "FAILED"
        },
    )
    save(docs / "cycle-9-validation.json", validation)
    timing = dict(
        repeats=len(scenarios["incremental_timing"]),
        median_incremental_seconds=statistics.median(
            r["incremental_seconds"] for r in scenarios["incremental_timing"]
        ),
        median_full_two_message_seconds=statistics.median(
            r["recomputed_prefix_seconds"] for r in scenarios["incremental_timing"]
        ),
        scope="Authored parser-only matched observation quality; model forwards and runtime startup excluded from both timings",
    )
    save(
        docs / "cycle-9-incremental-results.json",
        dict(
            timing=timing,
            scheduling=scenarios["scheduling"],
            full_semantic_gate="BLOCKED_ANNOTATION",
        ),
    )
    # Static publication artifacts, with exact metrics and explicit component labels.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    names = list("ABCDEFG")
    ax[0].bar(
        names,
        [component["summary"][a]["span"]["macro_f1"] for a in names],
        color=["#8395a7"] * 4 + ["#2074a0", "#df8b38", "#df8b38"],
    )
    ax[0].set(
        ylabel="Exact entity-span macro F1",
        title="64 held-back component documents",
        ylim=(0, 0.4),
    )
    contrasts = component["intervals"]
    names = list("DEFG")
    means = [contrasts[a]["mean"] * 100 for a in names]
    ax[1].errorbar(
        names,
        means,
        yerr=[
            [means[i] - contrasts[a]["lower"] * 100 for i, a in enumerate(names)],
            [contrasts[a]["upper"] * 100 - means[i] for i, a in enumerate(names)],
        ],
        fmt="o",
        capsize=4,
        color="#2074a0",
    )
    ax[1].axhline(0, color="gray", linewidth=0.8)
    ax[1].set(
        ylabel="Span F1 difference vs C (percentage points)",
        title="Adjusted source-cluster intervals",
    )
    fig.suptitle(
        "Component spans only — full semantic gates blocked by missing annotation",
        fontsize=11,
    )
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(docs / ("cycle-9-component-quality." + extension))
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    names = ["C isolated", "C batch 8", "D contextual"]
    keys = ["C", "C-batch8", "D"]
    ax[0].bar(
        names,
        [aggregates[k]["forward_calls"] for k in keys],
        color=["#8395a7", "#7aa6b8", "#2074a0"],
    )
    ax[0].set(
        ylabel="Actual forward calls", title="Matched syntactic spans: 16 documents"
    )
    ax[1].bar(
        names,
        [aggregates[k]["seconds"] for k in keys],
        color=["#8395a7", "#7aa6b8", "#2074a0"],
    )
    ax[1].set(
        ylabel="Measured warm CPU seconds",
        title="Model load shown separately; fixed arm order",
    )
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(docs / ("cycle-9-late-chunking-cost." + extension))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for policy, record in scenarios["scheduling"].items():
        ax.step(
            [r["operations"] for r in record["trace"]],
            [r["task_path_recall"] for r in record["trace"]],
            where="post",
            label=policy,
        )
    ax.set(
        xlabel="Completed stage operations",
        ylabel="Authored task path recall",
        title="12 authored messages; three supplied task priorities",
    )
    ax.legend()
    fig.tight_layout()
    for extension in ("png", "svg", "pdf"):
        fig.savefig(docs / ("cycle-9-anytime-cost." + extension))
    plt.close(fig)
    # Matplotlib emits whitespace at SVG path line endings; normalize formatting
    # without changing path geometry or the numeric figure data.
    for path in docs.glob("cycle-9-*.svg"):
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
    print(
        json.dumps(
            dict(
                status="PASS",
                component_documents=64,
                neural_documents=16,
                actual_neural_graph_atoms=len(graphs[0]),
                fresh_inference_max_abs=replay_error,
                corpus_hashes_equal=True,
                timing=timing,
                boundaries={k: v["macro_f1"] for k, v in boundaries.items()},
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-9")
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    args = parser.parse_args()
    run(args.root, args.runtime)
