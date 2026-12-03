"""Natural task-binding active-evidence pilot with matched declared-cost controls."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from perception.active import (
    ConditionalEvidencePolicy,
    EvidenceAction,
    fit_conditional_gain,
    predict_conditional_gain,
)
from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle6_corpus import sha
from .cycle7_dialogue import Linker, load, observations
from .cycle7_metrics import ratio_interval
from .cycle7_observations import inputs
from .cycle7_primary import fit_logistic

ARMS = ("base", "episodic", "parser", "coref", "generative", "abstain")


def canonical_state(values):
    return {(str(k), str(v).casefold()) for k, vs in values.items() for v in vs}


def bindings(values):
    return {
        (o["slot"], o["value"].casefold())
        for o in values
        if not o.get("negated") and not o.get("modality")
    }


def features(row, base, history):
    text = row["text"][row["current_start"] :]
    return [
        len(text),
        len(base),
        len(history),
        sum(len(o.get("alternatives", [])) > 1 for o in base),
        float(bool(re.search(r"\b(it|that|they|there|them|this)\b", text, re.I))),
        float(
            bool(re.search(r"\b(actually|instead|rather|sorry|change)\b", text, re.I))
        ),
        float(bool(re.search(r"\b(not|never|no)\b", text, re.I))),
        float(np.mean([o.get("margin", 0) for o in base])) if base else 0,
    ]


def cohort(root, split, final=False):
    root = Path(root)
    corpus, schemas = load(root, final)
    linker = Linker(corpus, schemas)
    dialogues = {d["id"]: d for ds in corpus.values() for d in ds}
    cached = {}
    output = []
    for row in inputs(root):
        if row["split"] != split:
            continue
        d = dialogues[row["dialogue"]]
        if d["id"] not in cached:
            cached[d["id"]] = {
                arm: observations(root, d, arm) for arm in ("conservative", "parser")
            }
        parsed = cached[d["id"]]
        base = parsed["conservative"][row["id"]]
        history = []
        prefix = ""
        for turn in d["turns"]:
            if turn["id"] == row["id"]:
                break
            if turn["speaker"] == "USER":
                history.extend(parsed["conservative"][turn["id"]])
            prefix += "\n" + turn["text"]
        state = {}
        for o in history + base:
            if not o.get("negated") and not o.get("modality"):
                state[o["slot"]] = [o["value"]]
        values = {
            "base": bindings(base),
            "episodic": canonical_state(state),
            "parser": bindings(parsed["parser"][row["id"]]),
            "abstain": set(),
        }
        costs = {"base": 0.0, "episodic": 0.0, "parser": 0.0, "abstain": 0.0}
        component = {}
        for kind in ("coref", "generative"):
            record = json.loads(
                (root / ("learned-" + kind) / (digest(row["id"]) + ".json")).read_text()
            )
            if record["id"] != row["id"]:
                raise ValueError("Observation identity mismatch")
            spans = record["observations"]["spans"]
            current = [
                (
                    s["start"] - row["current_start"],
                    s["end"] - row["current_start"],
                    s["kind"],
                )
                for s in spans
                if s["start"] >= row["current_start"]
            ]
            text = row["text"][row["current_start"] :]
            linked = (
                linker.link(text, prefix, linker.spans(text), current)
                if record["status"] == "VALID"
                else base
            )
            # Keep scope from validated generative spans. Coreference has unknown
            # polarity; it is a proposal, never an assertion of world truth.
            for o in linked:
                for s in spans:
                    if (
                        s["start"] == o["start"] + row["current_start"]
                        and s["end"] == o["end"] + row["current_start"]
                    ):
                        if s["polarity"] == "negative":
                            o["negated"] = True
                        if s["modality"] in ("quoted", "possible", "hypothetical"):
                            o["modality"] = True
            values[kind] = bindings(linked)
            # Prior-turn antecedents remain alternatives; unresolved scope does
            # not authorize automatically asserting their values in this turn.
            costs[kind] = record["seconds"]
            component[kind] = dict(
                valid=record["status"] == "VALID",
                error=record["error"],
                source_spans=len(spans),
                relations=len(record["observations"]["relations"]),
                current_offsets=[(a, b) for a, b, _ in current],
                unresolved_coreference_links=len(
                    record.get("coreference_clusters", [])
                ),
            )
        start = time.perf_counter()
        retrieved = observations(root, d, "conservative")
        replay = {}
        for turn in d["turns"]:
            for o in retrieved.get(turn["id"], []):
                if not o.get("negated") and not o.get("modality"):
                    replay[o["slot"]] = [o["value"]]
            if turn["id"] == row["id"]:
                break
        if canonical_state(replay) != values["episodic"]:
            raise ValueError("Episodic replay drift")
        costs["episodic"] = time.perf_counter() - start
        # Cost includes full parser pass allocated per user turn. Cached replay
        # itself does not pretend to be a fresh neural invocation.
        import gzip

        payload = json.loads(
            gzip.decompress(
                (root / "sgd-parser" / (digest(d["id"]) + ".json.gz")).read_bytes()
            )
        )
        costs["parser"] = payload["seconds"] / payload["user_turns"]
        label = d["labels"][row["id"]]
        gold = canonical_state(label["state"])
        f1 = {
            a: (2 * len(v & gold) / (len(v) + len(gold)) if v or gold else 1.0)
            for a, v in values.items()
        }
        exact = {a: float(v == gold) for a, v in values.items()}
        slots = {(s["start"], s["end"]) for s in label["slots"]}
        for kind in component:
            spans = set(component[kind].pop("current_offsets"))
            component[kind].update(
                annotated_spans=len(slots),
                recovered_annotated_spans=len(slots & spans),
                precision="Unavailable: task-slot gold is not exhaustive semantic span annotation",
            )
        output.append(
            dict(
                id=row["id"],
                dialogue=row["dialogue"],
                features=features(row, base, history),
                f1=f1,
                exact=exact,
                costs=costs,
                components=component,
                annotated_slots=len(slots),
                gold_span_binding_f1=(
                    2
                    * len(bindings(observations(root, d, "gold")[row["id"]]) & gold)
                    / (
                        len(bindings(observations(root, d, "gold")[row["id"]]))
                        + len(gold)
                    )
                    if gold
                    else 1.0
                ),
                duplicate_evidence=len(history)
                + len(base)
                - len(
                    {
                        (
                            o["observation_id"],
                            o["start"],
                            o["end"],
                            o["slot"],
                            o["value"],
                        )
                        for o in history + base
                    }
                ),
            )
        )
    return output


def assign(rows, lock, weight):
    x = np.array([r["features"] for r in rows])
    estimates = {
        a: np.clip(predict_conditional_gain(lock["models"][a], x), 0, 1) for a in ARMS
    }
    policy = ConditionalEvidencePolicy()
    choices = []
    for i, r in enumerate(rows):
        actions = [
            EvidenceAction(
                a,
                (
                    "episodic-retrieval"
                    if a == "episodic"
                    else "abstain" if a == "abstain" else "stronger-extractor"
                ),
                lock["costs"][a],
                a + "-local-observation",
                "local",
                (
                    ("low-loss", float(estimates[a][i]), 0.0),
                    ("high-loss", 1 - float(estimates[a][i]), 1.0),
                ),
                "Malformed output abstains; source-valid hypotheses may still be semantically wrong",
                frozenset({r["id"] + ":" + a}),
            )
            for a in ARMS
            if a != "base"
        ]
        chosen = policy.choose(
            actions,
            1 - float(estimates["base"][i]),
            remaining_budget=max(lock["costs"].values()),
            cost_weight=weight,
        )
        choices.append(chosen.identifier if chosen else "base")
    return choices


def selection(root):
    root = Path(root)
    dev = cohort(root, "development")
    cal = cohort(root, "calibration")
    x = np.array([r["features"] for r in dev])
    cx = np.array([r["features"] for r in cal])
    lock = dict(
        models={},
        calibrators={},
        costs={a: float(np.mean([r["costs"][a] for r in dev])) for a in ARMS},
        scope="Three-turn learned observation cohort; full preceding conservative episodic packets; task-binding F1 diagnostic, independent semantic quality unavailable",
        actions=dict(
            widen="Evaluated independently in fresh FEWS nested-width experiment; unavailable on this slot pilot",
            concept_retrieval="Unavailable: no independent typed concept relation store",
            episodic_retrieval="Local immutable preceding-turn packets, never future turns",
            stronger_extractor="Pinned parser/coreference/generative observations; malformed output abstains",
            clarification="Unavailable: no held-out human responses, no simulated answers",
            abstain="Empty decision with zero action cost",
        ),
        distribution="Two-point moment-matching surrogate for bounded expected F1 loss; not a claim that semantic observations are binary",
        development_rows=len(dev),
        calibration_rows=len(cal),
        source_hashes={
            k: sha(root / k)
            for k in (
                "learned-coref/identity.json",
                "learned-generative/identity.json",
                "sgd-summary.json",
            )
        },
    )
    for a in ARMS:
        lock["models"][a] = fit_conditional_gain(x, [r["f1"][a] for r in dev])
        lock["calibrators"][a] = fit_logistic(cx, [r["exact"][a] for r in cal])
    attempts = []
    for weight in (0, 0.001, 0.01, 0.1, 1, 10, 100):
        chosen = assign(dev, lock, weight)
        attempts.append(
            dict(
                weight=weight,
                f1=float(np.mean([r["f1"][a] for r, a in zip(dev, chosen)])),
                cost=float(np.mean([lock["costs"][a] for a in chosen])),
            )
        )
    maximum = max(a["f1"] for a in attempts)
    lock["cost_weight"] = min(
        (a for a in attempts if a["f1"] >= maximum - 0.01),
        key=lambda a: (a["cost"], a["weight"]),
    )["weight"]
    lock["attempts"] = attempts
    lock["fixed_order"] = sorted(
        ARMS,
        key=lambda a: (-float(np.mean([r["f1"][a] for r in dev])), lock["costs"][a], a),
    )
    lock["global_gain_per_cost"] = {
        a: float(np.mean([r["f1"][a] - r["f1"]["base"] for r in dev]))
        / max(1e-8, lock["costs"][a])
        for a in ARMS
    }
    lock["selected_observer"] = min(
        ("parser", "coref", "generative"),
        key=lambda a: (-float(np.mean([r["f1"][a] for r in dev])), lock["costs"][a], a),
    )
    lock["semantic_gate"] = (
        "BLOCKED: independent semantic component gold unavailable; task-state annotations are a distinct endpoint"
    )
    save(root / "active-selection.json", lock)
    save("docs/semantic-perception/cycle-7-active-selection.json", lock)
    save(root / "active-development.json", dict(development=dev, calibration=cal))


def interval(a, b, rows, family=4):
    # Existing dialogue bootstrap uses 2000 replicates, seed 7.
    values = {}
    for r, x, y in zip(rows, a, b):
        values.setdefault(r["dialogue"], []).append(float(x - y))
    names = sorted(values)
    sums = np.array([sum(values[n]) for n in names])
    counts = np.array([len(values[n]) for n in names])
    rng = np.random.default_rng(7)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=2000)
    samples = (draws @ sums) / (draws @ counts)
    return dict(
        estimate=float((sums.sum() / counts.sum())),
        adjusted=np.quantile(samples, [0.025 / family, 1 - 0.025 / family]).tolist(),
        dialogues=len(names),
        observations=len(rows),
        adequate=len(rows) >= 20 and len(names) >= 5,
        repetitions=2000,
        seed=7,
    )


def risk_interval(errors, accepted, rows):
    grouping = [dict(document=r["dialogue"], expression=r["dialogue"]) for r in rows]
    result = ratio_interval(errors, accepted, grouping, family=4)
    result["groups"] = {"dialogue": result["groups"]["document"]}
    return result


def final(root):
    root = Path(root)
    lock = json.loads((root / "active-selection.json").read_text())
    rows = cohort(root, "final", True)
    conditional = assign(rows, lock, lock["cost_weight"])
    rng = np.random.default_rng(7)
    # Same action multiset => exactly equal declared aggregate budget. These
    # controls deliberately do not use final outcomes in their assignment.
    ordered = sorted(
        range(len(rows)), key=lambda i: digest(["active-control", rows[i]["id"]])
    )
    fixed_actions = sorted(conditional, key=lambda a: lock["fixed_order"].index(a))
    global_actions = sorted(
        conditional, key=lambda a: (-lock["global_gain_per_cost"][a], a)
    )
    fixed = ["base"] * len(rows)
    glob = fixed.copy()
    for i, a, b in zip(ordered, fixed_actions, global_actions):
        fixed[i] = a
        glob[i] = b
    choices = dict(
        conditional=conditional,
        random=rng.permutation(conditional).tolist(),
        fixed=fixed,
        global_policy=glob,
    )
    choices.update({a: [a] * len(rows) for a in ARMS})
    outcomes = {
        name: np.array([r["f1"][a] for r, a in zip(rows, selected)])
        for name, selected in choices.items()
    }
    report = dict(
        scope=lock["scope"],
        rows=len(rows),
        models={},
        components={},
        independent_semantic_gate=lock["semantic_gate"],
        live_execution="The 256 local extractor input rows were executed under neural leases; final policy evaluation replays cached neural outcomes. Episodic retrieval includes archive read, validation and chronological reconstruction. Separate eight-row development receipt measures actual local action dispatch; no claim of online final extractor dispatch.",
        gold_observation_task_f1=float(
            np.mean([r["gold_span_binding_f1"] for r in rows])
        ),
        duplicate_packet_count=sum(r["duplicate_evidence"] for r in rows),
    )
    measured = {}
    for name, chosen in choices.items():
        actual = np.array([r["costs"][a] for r, a in zip(rows, chosen)])
        declared = np.array([lock["costs"][a] for a in chosen])
        correct = np.array([r["exact"][a] for r, a in zip(rows, chosen)])
        confidence = np.array(
            [
                predict(lock["calibrators"][a], [r["features"]])[0]
                for r, a in zip(rows, chosen)
            ]
        )
        accepted = confidence >= 0.95
        errors = accepted & (correct == 0)
        measured[name] = dict(cost=actual, accepted=accepted, errors=errors)
        oracle = np.array([max(r["f1"].values()) for r in rows])
        report["models"][name] = dict(
            mean_task_binding_f1=float(outcomes[name].mean()),
            exact_state_accuracy=float(correct.mean()),
            actual_action_seconds=float(actual.sum()),
            declared_action_seconds=float(declared.sum()),
            action_counts=dict(Counter(chosen)),
            baseline_difference=interval(outcomes[name], outcomes["base"], rows),
            regret_to_final_label_oracle=float(np.mean(oracle - outcomes[name])),
            brier=float(np.mean((confidence - correct) ** 2)),
            accepted=int(accepted.sum()),
            selective_errors=int(np.sum(accepted & (correct == 0))),
            selective_risk=(
                float(np.mean(1 - correct[accepted])) if accepted.any() else None
            ),
            selective_risk_interval=risk_interval(errors, accepted, rows),
        )
    for control in ("fixed", "global_policy", "random"):
        comparison = interval(outcomes["conditional"], outcomes[control], rows)
        a, b = report["models"]["conditional"], report["models"][control]
        comparison["declared_budget_equal"] = (
            abs(a["declared_action_seconds"] - b["declared_action_seconds"]) < 1e-8
        )
        comparison["actual_cost_ratio"] = (
            a["actual_action_seconds"] / b["actual_action_seconds"]
            if b["actual_action_seconds"] > 0
            else None
        )
        comparison["actual_budget_matched"] = abs(
            a["actual_action_seconds"] - b["actual_action_seconds"]
        ) <= 0.01 * max(a["actual_action_seconds"], b["actual_action_seconds"], 1e-12)
        names = sorted({r["dialogue"] for r in rows})
        group = np.array([names.index(r["dialogue"]) for r in rows])
        draws = np.random.default_rng(7).multinomial(
            len(names), np.full(len(names), 1 / len(names)), size=2000
        )
        total = lambda values: draws @ np.bincount(
            group, weights=values, minlength=len(names)
        )
        costs = [total(measured[n]["cost"]) for n in ("conditional", control)]
        valid = costs[1] > 0
        saving = 1 - costs[0][valid] / costs[1][valid]
        comparison["actual_cost_saving"] = (
            1 - comparison["actual_cost_ratio"]
            if comparison["actual_cost_ratio"] is not None
            else None
        )
        comparison["actual_cost_saving_adjusted"] = (
            np.quantile(saving, [0.025 / 4, 1 - 0.025 / 4]).tolist()
            if len(saving)
            else None
        )
        accepted = [total(measured[n]["accepted"]) for n in ("conditional", control)]
        errors = [total(measured[n]["errors"]) for n in ("conditional", control)]
        valid = (accepted[0] > 0) & (accepted[1] > 0)
        difference = (
            errors[0][valid] / accepted[0][valid]
            - errors[1][valid] / accepted[1][valid]
        )
        bounds = [
            report["models"][n]["selective_risk_interval"]
            for n in ("conditional", control)
        ]
        adequate = all(
            v["groups"]["dialogue"]["adequate"] and v["conservative_envelope"]
            for v in bounds
        )
        upper = (
            max(
                float(np.quantile(difference, 1 - 0.025 / 4)),
                bounds[0]["conservative_envelope"][1]
                - bounds[1]["conservative_envelope"][0],
            )
            if adequate and len(difference)
            else None
        )
        comparison["selective_risk_increase_upper"] = upper
        comparison["selective_risk_margin"] = 0.01
        comparison["selective_risk_gate"] = (
            "INCONCLUSIVE" if upper is None else "PASS" if upper <= 0.01 else "FAIL"
        )
        comparison["semantic_gate"] = (
            "BLOCKED: task-binding endpoint and no independent semantic gold"
        )
        comparison["task_binding_gain_diagnostic"] = (
            "PASS"
            if comparison["estimate"] >= 0.05
            and comparison["adjusted"][0] > 0
            and comparison["actual_budget_matched"]
            and comparison["selective_risk_gate"] == "PASS"
            else "FAIL_OR_COST_UNMATCHED"
        )
        comparison["task_binding_cost_diagnostic"] = (
            "PASS"
            if comparison["actual_cost_saving"] is not None
            and comparison["actual_cost_saving"] >= 0.25
            and comparison["actual_cost_saving_adjusted"]
            and comparison["actual_cost_saving_adjusted"][0] >= 0.25
            and comparison["adjusted"][0] >= -0.01
            and comparison["selective_risk_gate"] == "PASS"
            else "FAIL_OR_INCONCLUSIVE"
        )
        report.setdefault("comparisons", {})[control] = comparison
    for kind in ("coref", "generative"):
        items = [r["components"][kind] for r in rows]
        report["components"][kind] = dict(
            valid=sum(r["valid"] for r in items),
            invalid=len(items) - sum(r["valid"] for r in items),
            error_counts=dict(Counter(r["error"] for r in items if r["error"])),
            source_valid_spans=sum(r["source_spans"] for r in items),
            unverified_relations=sum(r["relations"] for r in items),
            annotated_span_denominator=sum(r["annotated_spans"] for r in items),
            annotated_spans_recovered=sum(
                r["recovered_annotated_spans"] for r in items
            ),
            semantic_precision="UNAVAILABLE: annotations not exhaustive",
            scope_semantics="Coreference polarity/modality unknown; ambiguous antecedents are alternatives, not facts",
        )
    save(root / "active-results.json", report)
    save("docs/semantic-perception/cycle-7-active-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(selection=selection, final=final)[a.stage](a.root)
