"""Apply preregistered gates and publish a text-free failure census after scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN

from .cycle4 import PAIRS
from .cycle4_corpus import load, save
from .cycle4_metrics import interval


def run(root):
    root = Path(root)
    report = json.loads((root / "results.json").read_text())
    rows, _ = load(root, final=True)
    rows = [r for r in rows if r["split"] == "evaluation"]
    strict = np.array(
        [i for i, r in enumerate(rows) if r["source"] in {"semeval2013", "semeval2015"}]
    )
    gates = dict(
        defaults_enabled=False,
        routing_enabled=False,
        automatic_concept_promotion=False,
        transfer={},
        residual={},
        open_set={},
        incremental={},
        high_width={},
    )
    for a, b in PAIRS:
        absolute = f"absolute-{a}-{b}-50000-0"
        for label, key, margin in (
            ("transfer", absolute + f":native-{b}", -0.05),
            ("residual", f"residual-centroid-none-{a}-{b}:" + absolute, 0),
        ):
            evidence = report["comparisons"].get(key)
            estimates = list(evidence["intervals"].values()) if evidence else []
            passed = len(estimates) == 2 and all(
                v and v["family6_low"] > margin for v in estimates
            )
            gates[label][f"{a}-{b}"] = dict(
                status="PASS_RESEARCH" if passed else "NOT_ESTABLISHED",
                comparison=key,
                threshold=margin,
                decision="Both document and expression Bonferroni-family6 lower bounds must exceed the locked margin",
                intervals=evidence["intervals"] if evidence else None,
            )
    for name, result in report["methods"].items():
        method = result["method"]
        if not (
            name in {"native-0", "native-1", "native-2", "native-3", "lexical-prior"}
            or method["kind"] in {"primary", "highwidth"}
            and method.get("seed") == 0
            and method.get("n")
            in {5000 if method["kind"] == "highwidth" else 50000, 50000}
        ):
            continue
        branch = result["metrics"]["source_disjoint"]["gated"]
        if "open_set" not in branch:
            continue
        value = branch["open_set"]
        precision, recall = value["unknown_precision"], value["unknown_recall"]
        coverage, error = value["known_commitment_coverage"], value["selective_error"]
        unknown = (
            precision is not None
            and recall is not None
            and precision >= 0.8
            and recall >= 0.7
        )
        known = (
            coverage is not None
            and error is not None
            and coverage >= 0.2
            and error <= 0.05
        )
        uncertainty = branch.get("open_set_intervals", {})
        unknown_supported = bool(uncertainty) and all(
            v["metrics"].get("unknown_precision")
            and v["metrics"].get("unknown_recall")
            and v["metrics"]["unknown_precision"]["low"] >= 0.8
            and v["metrics"]["unknown_recall"]["low"] >= 0.7
            for v in uncertainty.values()
        )
        known_supported = bool(uncertainty) and all(
            v["metrics"].get("known_commitment_coverage")
            and v["metrics"].get("selective_error")
            and v["metrics"]["known_commitment_coverage"]["low"] >= 0.2
            and v["metrics"]["selective_error"]["high"] <= 0.05
            for v in uncertainty.values()
        )
        gates["open_set"][name] = dict(
            unknown_point_target=bool(unknown),
            known_point_target=bool(known),
            unknown_supported_by_both_intervals=bool(unknown_supported),
            known_supported_by_both_intervals=bool(known_supported),
            unknown_precision=precision,
            unknown_recall=recall,
            known_commitment_coverage=coverage,
            selective_error=error,
            zero_coverage_is_success=False,
            uncertainty=uncertainty,
            intervals_note="Nominal 95% clustered intervals reported separately; not a new preregistered threshold",
        )
    for model in range(3):
        value = json.loads((root / f"incremental-{model}.json").read_text())
        ci = value["correction_gain_interval"]
        drift = max(
            (v.get("replay_drift", 0) for v in value["methods"].values()), default=0
        )
        gates["incremental"][str(model)] = dict(
            authored_status="PASS_AUTHORED_DIAGNOSTIC"
            if ci["low"] > 0 and drift <= 1e-10
            else "NOT_ESTABLISHED",
            authored_gain=value["correction_gain"],
            interval=ci,
            replay_drift=drift,
            generalization_status="BLOCKED_NATURAL_EVIDENCE",
            automatic_coreference_validated=False,
            note="Gold correction/retraction gain on four held-out authored expressions; automatic qualifier/coreference results are separate",
        )
    gates["high_width"] = dict(
        status="BLOCKED_RESOURCE",
        reason="Native 2560D bounded pilot cannot substitute for the preregistered 50k matched-width gate",
        bounded_results_available=any(
            r["method"]["kind"] == "highwidth" for r in report["methods"].values()
        ),
        missing_native_widths=[4096],
        rectangular_maps_invertible=False,
    )
    # Width comparisons are descriptive and paired on the same fresh queries.
    comparisons = {}
    if (root / "legacy-results.json").exists():
        for current, legacy in (
            ("native-0", "native-0"),
            ("native-1", "native-1"),
            ("native-2", "native-2"),
            ("native-3", "native-0"),
        ):
            if current not in report["methods"]:
                continue
            first = np.load(root / "ranks" / (current + ".npz"))
            second = np.load(root / "legacy-ranks" / (legacy + ".npz"))
            comparisons[current + ":legacy-" + legacy] = dict(
                exploratory=True,
                isolation_of_dimension=False,
                note="Different checkpoints and frozen view selection; dimensionality alone is not the treatment",
                intervals={
                    group: interval(
                        first["mrr"][strict],
                        second["mrr"][strict],
                        [rows[i] for i in strict],
                        "mean",
                        group,
                    )
                    for group in ("document", "expression")
                },
            )
    gates["fresh_768_comparisons"] = comparisons
    bounded = {}
    for name, result in report["methods"].items():
        method = result["method"]
        if not (
            name.startswith("high-pca-") or name.startswith("high-random_projection-")
        ) or name.endswith(("-native", "-projected")):
            continue
        full = f"highwidth-{method['source']}-{method['target']}-{method['n']}-0"
        if full not in report["methods"]:
            continue
        first = np.load(root / "ranks" / (full + ".npz"))
        second = np.load(root / "ranks" / (name + ".npz"))
        bounded[full + ":" + name] = dict(
            exploratory=True,
            training_n=method["n"],
            native_width=2560,
            reduced_width=method["dimension"],
            intervals={
                group: interval(
                    first["mrr"][strict],
                    second["mrr"][strict],
                    [rows[i] for i in strict],
                    "mean",
                    group,
                )
                for group in ("document", "expression")
            },
        )
    gates["bounded_high_width_comparisons"] = bounded
    save(root / "gates.json", gates)

    census = dict(
        raw_text_included=False,
        final_queries=len(rows),
        strict_queries=len(strict),
        methods={},
    )
    selected = ["native-0", "native-1", "native-2", "lexical-prior"] + [
        f"absolute-{a}-{b}-50000-0" for a, b in PAIRS
    ]
    for name in selected:
        rank = np.load(root / "ranks" / (name + ".npz"))
        wrong = [
            i for i in strict if rows[i]["target"] != UNKNOWN and not rank["correct"][i]
        ]
        census["methods"][name] = dict(
            known_errors=len(wrong),
            sources=dict(Counter(rows[i]["source"] for i in wrong)),
            pos=dict(Counter(rows[i].get("pos", "missing") for i in wrong)),
            multiword=sum(" " in rows[i]["expression"] for i in wrong),
            error_observation_ids=[rows[i]["id"] for i in wrong[:100]],
            selection="First 100 in frozen corpus order, not hand-picked examples",
        )
    save(root / "failure-census.json", census)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    run(args.root)
