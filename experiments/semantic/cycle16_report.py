"""Numeric reporting of frozen receipts; never runs inference or changes selection."""

import json
from pathlib import Path
import numpy as np
from .cycle16_common import ROOT, PUBLIC
from .cycle4_corpus import save
from .cycle8_corpus import sha


def read(path):
    return json.loads(Path(path).read_text())


def components(rows):
    from .cycle11_evaluate import aggregate
    from .cycle16_components import METRICS

    arms = {
        a: {r["id"]: r for r in rows if r["arm"] == a} for a in {r["arm"] for r in rows}
    }
    base, treatment = arms["reference"], arms["reference-composition"]
    ids = sorted(base)
    assert ids == sorted(treatment)
    rng = np.random.default_rng(16)
    samples = rng.integers(0, len(ids), size=(10000, len(ids)))
    intervals = {}
    for metric in ["argument", "role", "grouping"]:
        values = []
        for arm in [base, treatment]:
            c = np.array(
                [
                    [arm[i][metric][k] for k in ["tp", "predicted", "gold", "f1"]]
                    for i in ids
                ]
            )
            pooled = c[samples][:, :, :3].sum(1)
            den = pooled[:, 1] + pooled[:, 2]
            micro = np.divide(
                2 * pooled[:, 0], den, out=np.zeros(len(den)), where=den != 0
            )
            values.append(dict(macro=c[samples][:, :, 3].mean(1), micro=micro))
        intervals[metric] = {
            key: dict(
                delta=float(
                    np.mean(
                        [
                            treatment[i][metric]["f1"] - base[i][metric]["f1"]
                            for i in ids
                        ]
                    )
                )
                if key == "macro"
                else (
                    2
                    * sum(treatment[i][metric]["tp"] for i in ids)
                    / max(
                        1,
                        sum(
                            treatment[i][metric]["predicted"]
                            + treatment[i][metric]["gold"]
                            for i in ids
                        ),
                    )
                    - 2
                    * sum(base[i][metric]["tp"] for i in ids)
                    / max(
                        1,
                        sum(
                            base[i][metric]["predicted"] + base[i][metric]["gold"]
                            for i in ids
                        ),
                    )
                ),
                paired_interval=np.quantile(
                    values[1][key] - values[0][key], [0.05 / 6, 1 - 0.05 / 6]
                ).tolist(),
            )
            for key in ["macro", "micro"]
        }
    return dict(
        summary=aggregate(rows, "arm", METRICS),
        paired=intervals,
        sources=len(ids),
        seed=16,
        resamples=10000,
        alpha_family=0.05,
        endpoints=3,
        exposure="EXPOSED_REGRESSION_OR_DEVELOPMENT",
        unchanged_global_controls=sum(
            base[i]["controls"] == treatment[i]["controls"] for i in ids
        ),
        identical_component_sets=sum(
            base[i]["native_predictions"] == treatment[i]["native_predictions"]
            for i in ids
        ),
    )


def worker(path):
    data = read(path)
    rows = data["records"]
    return dict(
        profile=data["profile"],
        scenarios=len({r["scenario"] for r in rows}),
        prefixes=len(rows),
        native_correct=sum(r["native_check"]["correct"] for r in rows),
        delivered_faithful=sum(r["delivery_fidelity"] for r in rows),
        useful=sum(
            r["delivery_fidelity"]
            and r["native_check"]["correct"]
            and not r["failure"]
            and r["job"]["status"] == "done"
            for r in rows
        ),
        rows=[
            {
                k: r[k]
                for k in [
                    "case",
                    "native_check",
                    "delivery_fidelity",
                    "delivered_check",
                    "failure",
                    "job",
                    "seconds",
                ]
            }
            | dict(
                calls=len(r["pages"]),
                characters=sum(p["characters"] for p in r["pages"]),
                max_envelope=max(p["characters"] for p in r["pages"]),
            )
            for r in rows
        ],
    )


def main():
    development = (
        read(ROOT / "development-components-controls/results.json")["records"]
        + read(ROOT / "development-components-composition/results.json")["records"]
    )
    value = dict(development=components(development))
    regression = ROOT / "acceptance-components/results.json"
    if regression.exists():
        value["regression"] = components(read(regression)["records"])
    save(PUBLIC / "cycle-16-components.json", value)
    records = {}
    for name in [
        "development-reference-full",
        "development-composition-full",
        "development-ablation-shared",
        "development-ablation-binding",
        "development-integrity-prefixes",
        "acceptance-worker-reference",
        "acceptance-worker-composition",
    ]:
        path = ROOT / name / "results.json"
        if path.exists():
            records[name] = worker(path)
    save(PUBLIC / "cycle-16-worker-results.json", records)
    trials = []
    from .cycle16_matrix import schedule

    for row in schedule():
        path = ROOT / row["name"] / "results.json"
        if not path.exists():
            continue
        result = read(path)
        result.pop("planned_calls", None)
        result["trial"] = row["name"]
        result["receipt_sha256"] = sha(path)
        result["useful"] = bool(
            result["status"] == "PASS"
            and result["native_check"]
            and result["native_check"]["correct"]
            and result["delivery_fidelity"]
            and result["delivered_check"]
            and result["delivered_check"]["correct"]
            and not result["consumer_errors"]
        )
        if result["journey"]:
            result["useful"] &= all(
                c["correct"] for c in result["prefix_checks"]
            ) and all(result["journey_prefix_fidelity"])
            if row["scenario"] == "journey-shared":
                result["useful"] &= len(result["prefix_checks"]) == 3
            else:
                result["useful"] &= bool(
                    result["interrupted_cursor"]
                    and result["stale_cursor_seen"]
                    and result["restart"].get("ready")
                    and result["correction_support_audit"].get("derivation_withdrawn")
                )
        trials.append(result)
    save(
        PUBLIC / "cycle-16-main-results.json",
        dict(
            trials=trials,
            core_trials=sum(not r["journey"] for r in trials),
            journeys=sum(r["journey"] for r in trials),
            runtime_pass=sum(r["status"] == "PASS" for r in trials),
            native_correct=sum(
                bool(r["native_check"] and r["native_check"]["correct"]) for r in trials
            ),
            faithful=sum(r["delivery_fidelity"] for r in trials),
            useful=sum(r["useful"] for r in trials),
        ),
    )


if __name__ == "__main__":
    main()
