"""Contextual episodic policy with version-bounded reads and measured dispatch cost."""

import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

from perception.active import fit_conditional_gain, predict_conditional_gain
from perception.contracts import digest

from .cycle4_corpus import save
from .cycle7_dialogue import grouped_interval
from .cycle7_metrics import ratio_interval
from .cycle8_data import read
from .cycle8_dialogue import load, observations
from .cycle8_statistics import cost_saving


def bindings(values):
    state = {}
    for o in values:
        if not o.get("negated") and not o.get("modality"):
            state[o["slot"]] = o["value"].casefold()
    return state


def prepare(root):
    root = Path(root)
    corpus, _ = load(root)
    path = root / "episodic-snapshots.sqlite3"
    if path.exists():
        return
    temp = path.with_suffix(".tmp")
    with sqlite3.connect(temp) as connection:
        connection.execute(
            "CREATE TABLE snapshots (dialogue TEXT, turn INTEGER, state TEXT, version TEXT, PRIMARY KEY(dialogue,turn))"
        )
        for split in ("calibration", "development", "final"):
            for dialogue in corpus[split]:
                records = observations(root, dialogue, "conservative")
                state = {}
                seen = set()
                for turn in dialogue["turns"]:
                    if turn["speaker"] != "USER":
                        continue
                    for o in records[turn["id"]]:
                        identity = digest(
                            [
                                o["observation_id"],
                                o["start"],
                                o["end"],
                                o["slot"],
                                o["value"],
                            ]
                        )
                        if identity in seen:
                            continue
                        seen.add(identity)
                        state.update(bindings([o]))
                    payload = json.dumps(state, sort_keys=True)
                    connection.execute(
                        "INSERT INTO snapshots VALUES (?,?,?,?)",
                        (
                            dialogue["id"],
                            turn["turn"],
                            payload,
                            digest(
                                [dialogue["id"], turn["turn"], payload, sorted(seen)]
                            ),
                        ),
                    )
    temp.replace(path)


def cohort(root, split, final=False):
    root = Path(root)
    corpus, _ = load(root, final)
    rows = []
    with sqlite3.connect(
        "file:" + str((root / "episodic-snapshots.sqlite3").resolve()) + "?mode=ro",
        uri=True,
    ) as db:
        for dialogue in corpus[split]:
            records = observations(root, dialogue, "conservative")
            history = {}
            for turn in dialogue["turns"]:
                if turn["speaker"] != "USER":
                    continue
                base = bindings(records[turn["id"]])
                snapshot = db.execute(
                    "SELECT turn,state,version FROM snapshots WHERE dialogue=? AND turn<=? ORDER BY turn DESC LIMIT 1",
                    (dialogue["id"], turn["turn"]),
                ).fetchone()
                episodic = json.loads(snapshot[1])
                expected = dict(history)
                expected.update(base)
                if episodic != expected or snapshot[0] > turn["turn"]:
                    raise ValueError(
                        "Future-turn leakage or deterministic replay failure"
                    )
                gold = dialogue["labels"][turn["id"]]
                acceptable = {
                    k: {v.casefold() for v in values}
                    for k, values in gold["state"].items()
                }

                def quality(state):
                    tp = sum(v in acceptable.get(k, set()) for k, v in state.items())
                    return (
                        2 * tp / max(1, len(state) + len(acceptable))
                        if state or acceptable
                        else 1.0
                    )

                def exact(state):
                    return set(state) == set(acceptable) and all(
                        v in acceptable[k] for k, v in state.items()
                    )

                x = [
                    len(base),
                    len(history),
                    len(turn["text"]),
                    turn["turn"],
                    sum(
                        len(o.get("alternatives", [])) > 1 for o in records[turn["id"]]
                    ),
                    float(
                        bool(
                            re.search(
                                r"\b(it|they|there|that|them)\b", turn["text"], re.I
                            )
                        )
                    ),
                    float(
                        bool(
                            re.search(
                                r"\b(actually|instead|sorry|change|rather)\b",
                                turn["text"],
                                re.I,
                            )
                        )
                    ),
                ]
                rows.append(
                    dict(
                        id=turn["id"],
                        dialogue=dialogue["id"],
                        turn=turn["turn"],
                        base=base,
                        episodic=episodic,
                        version=snapshot[2],
                        features=x,
                        quality=dict(
                            base=quality(base),
                            episodic=quality(episodic),
                            abstain=quality({}),
                        ),
                        exact=dict(
                            base=exact(base),
                            episodic=exact(episodic),
                            abstain=not acceptable,
                        ),
                        correction={
                            a: [
                                state.get(slot)
                                in {v.casefold() for v in change["after"]}
                                for slot, change in gold["corrections"].items()
                            ]
                            for a, state in (
                                ("base", base),
                                ("episodic", episodic),
                                ("abstain", {}),
                            )
                        },
                    )
                )
                history = episodic
    return rows


def dispatch(db, row, action):
    if action == "episodic":
        found = db.execute(
            "SELECT turn,state,version FROM snapshots WHERE dialogue=? AND turn<=? ORDER BY turn DESC LIMIT 1",
            (row["dialogue"], row["turn"]),
        ).fetchone()
        if found is None or found[0] > row["turn"]:
            raise ValueError("Invalid episodic version")
        result = json.loads(found[1])
        if found[2] != row["version"]:
            raise ValueError("Immutable episodic snapshot changed")
        return result
    return dict(row["base"]) if action == "base" else {}


def measure(root, rows, choices, policy_lock=None):
    measurements = {name: np.zeros((3, len(rows))) for name in choices}
    with sqlite3.connect(
        "file:"
        + str((Path(root) / "episodic-snapshots.sqlite3").resolve())
        + "?mode=ro",
        uri=True,
    ) as db:
        for seed in range(3):
            rng = np.random.default_rng(seed)
            for i, row in enumerate(rows):
                names = list(choices)
                rng.shuffle(names)
                for name in names:
                    action = choices[name][i]
                    started = time.perf_counter()
                    if name == "conditional" and policy_lock is not None:
                        if policy_lock["threshold"] is None:
                            actual = "episodic"
                        else:
                            gain = float(
                                predict_conditional_gain(
                                    policy_lock["model"], np.array([row["features"]])
                                )[0]
                            )
                            actual = (
                                "episodic"
                                if gain >= policy_lock["threshold"]
                                else "base"
                            )
                        if actual != action:
                            raise ValueError(
                                "Live policy decision differs from reference"
                            )
                    result = dispatch(db, row, action)
                    elapsed = time.perf_counter() - started
                    if result != (
                        row[action] if action in {"base", "episodic"} else {}
                    ):
                        raise ValueError(
                            "Live dispatch disagrees with strictly bounded packet replay"
                        )
                    measurements[name][seed, i] = elapsed
    return {name: values.mean(0) for name, values in measurements.items()}, measurements


def choices(rows, lock):
    gain = predict_conditional_gain(
        lock["model"], np.array([r["features"] for r in rows])
    )
    threshold = lock["threshold"]
    conditional = (
        gain >= threshold if threshold is not None else np.ones(len(rows), bool)
    )
    count = int(round(lock["development_action_fraction"] * len(rows)))
    fixed = np.zeros(len(rows), bool)
    order = sorted(
        range(len(rows)), key=lambda i: digest(["cycle8-active-fixed", rows[i]["id"]])
    )
    fixed[order[:count]] = True
    random = np.zeros(len(rows), bool)
    random[np.random.default_rng(7).permutation(len(rows))[:count]] = True
    return dict(
        base=np.full(len(rows), "base", object),
        **{"always-episodic": np.full(len(rows), "episodic", object)},
        conditional=np.where(conditional, "episodic", "base"),
        fixed=np.where(fixed, "episodic", "base"),
        random=np.where(random, "episodic", "base"),
        abstain=np.full(len(rows), "abstain", object)
    )


def select(root):
    root = Path(root)
    prepare(root)
    rows = cohort(root, "development")
    x = np.array([r["features"] for r in rows])
    gain = np.array([r["quality"]["episodic"] - r["quality"]["base"] for r in rows])
    folds = np.array(
        [int(digest(["cycle8-active-fold", r["dialogue"]]), 16) % 5 for r in rows]
    )
    predicted = np.zeros(len(rows))
    for fold in range(5):
        train = folds != fold
        test = ~train
        if test.any():
            predicted[test] = predict_conditional_gain(
                fit_conditional_gain(x[train], gain[train]), x[test]
            )
    measured, _ = measure(
        root,
        rows,
        dict(
            base=np.full(len(rows), "base", object),
            episodic=np.full(len(rows), "episodic", object),
        ),
    )
    cost_increment = np.maximum(0, measured["episodic"] - measured["base"])
    attempts = []
    full = np.array([r["quality"]["episodic"] for r in rows])
    base = np.array([r["quality"]["base"] for r in rows])
    scale = float(max(cost_increment.mean(), 1e-12))
    # Expected gain per measured incremental cost reduces to this gain threshold
    # for the single admitted episodic action; per-query cost remains measured.
    for threshold in (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        active = predicted >= threshold
        q = np.where(active, full, base)
        cost = measured["base"] + active * cost_increment
        attempts.append(
            dict(
                threshold=threshold,
                quality=float(q.mean()),
                mean_seconds=float(cost.mean()),
                action_fraction=float(active.mean()),
            )
        )
    eligible = [a for a in attempts if a["quality"] >= full.mean() - 0.01]
    selected = (
        min(eligible, key=lambda a: (a["mean_seconds"], a["threshold"]))
        if eligible
        else None
    )
    lock = dict(
        model=fit_conditional_gain(x, gain),
        threshold=selected["threshold"] if selected else None,
        development_action_fraction=selected["action_fraction"] if selected else 1.0,
        development=attempts,
        expected_increment_seconds=scale,
        fold_counts=np.bincount(folds, minlength=5).tolist(),
        fit_scope="Development dialogue-grouped out-of-fold selection, no future turns or final labels",
        actions=["base", "versioned-episodic-snapshot", "abstain"],
        stronger_extractor="Measured separately in relation extraction; not secretly invoked by this episodic pilot",
        clarification="UNAVAILABLE: no real authorized responses",
        independent_relation_acquisition="UNAVAILABLE independent lexical/scope gold",
        quality_margin=0.01,
        risk_increase_margin=0.01,
        cost_saving=0.25,
        cost_parity_tolerance=0.01,
        seeds=[0, 1, 2],
        family=3,
        timing_scope="Direct local policy dispatch/read/deserialize; conditional prediction included in final timing, features precomputed for all policies; original conservative extraction and offline snapshot construction separate, no neural encoder saving",
    )
    save(root / "active-selection.json", lock)
    save("docs/semantic-perception/cycle-8-active-selection.json", lock)


def final(root):
    root = Path(root)
    lock = read("active-selection", root)
    rows = cohort(root, "final", True)
    allocation = choices(rows, lock)
    cost, raw = measure(root, rows, allocation, lock)
    outcomes = {
        name: np.array([r["quality"][a] for r, a in zip(rows, actions)])
        for name, actions in allocation.items()
    }
    exact = {
        name: np.array([r["exact"][a] for r, a in zip(rows, actions)], float)
        for name, actions in allocation.items()
    }
    groups = [r["dialogue"] for r in rows]
    accepted = {
        name: np.array(
            [
                bool(r[a]) if a in {"base", "episodic"} else False
                for r, a in zip(rows, actions)
            ]
        )
        for name, actions in allocation.items()
    }
    grouped_rows = [
        dict(document=r["dialogue"], expression=r["dialogue"]) for r in rows
    ]
    risks = {
        name: ratio_interval(
            (1 - exact[name]) * accepted[name], accepted[name], grouped_rows, family=3
        )
        for name in allocation
    }
    report = dict(
        methods={},
        comparisons={},
        ledger_replay_maximum_drift=0.0,
        future_turn_access=False,
        clarification="NOT_EXECUTED",
        timing_scope=lock["timing_scope"],
        policy_scope="Task-slot episodic memory, not lexical WSD or scope resolution",
    )
    for name, actions in allocation.items():
        correction = [v for r, a in zip(rows, actions) for v in r["correction"][a]]
        report["methods"][name] = dict(
            rows=len(rows),
            actions=dict(Counter(actions)),
            quality=float(outcomes[name].mean()),
            exact_state_accuracy=float(exact[name].mean()),
            correction_events=len(correction),
            correction_accuracy=float(np.mean(correction)) if correction else None,
            mean_seconds=float(cost[name].mean()),
            latency_quantiles=np.quantile(cost[name], [0.5, 0.95, 0.99]).tolist(),
            total_seconds=float(cost[name].sum()),
            seeds=[0, 1, 2],
            accepted_outputs=sum(
                bool(dispatch_state)
                for dispatch_state in [
                    r[a] if a in {"base", "episodic"} else {}
                    for r, a in zip(rows, actions)
                ]
            ),
        )
    for baseline in ("always-episodic", "fixed", "random"):
        quality = grouped_interval(
            outcomes["conditional"], outcomes[baseline], groups, family=3
        )
        state_error = grouped_interval(
            1 - exact["conditional"], 1 - exact[baseline], groups, family=3
        )
        cost_statistics = cost_saving(
            cost["conditional"], cost[baseline], grouped_rows, family=3
        )
        saving = dict(
            estimate=cost_statistics["estimate"],
            **cost_statistics["groups"]["document"],
            repetitions=2000,
            family=3,
            seed=7,
            estimand=cost_statistics["estimand"]
        )
        ratio = float(cost["conditional"].sum() / max(cost[baseline].sum(), 1e-12))
        a, b = (risks[n]["conservative_envelope"] for n in ("conditional", baseline))
        risk_upper = a[1] - b[0] if a is not None and b is not None else None
        passed = (
            quality["adequate"]
            and quality["adjusted"][0] >= -0.01
            and saving["adequate"]
            and saving["adjusted"][0] >= 0.25
            and 1 - ratio >= 0.25
            and risk_upper is not None
            and risk_upper <= 0.01
        )
        report["comparisons"][baseline] = dict(
            quality=quality,
            state_error_increase=state_error,
            selective_risk=dict(
                conditional=risks["conditional"],
                baseline=risks[baseline],
                conservative_increase_upper=risk_upper,
            ),
            cost_saving=saving,
            actual_cost_ratio=ratio,
            matched_cost=abs(ratio - 1) <= 0.01,
            gate="PASS" if passed else "FAIL",
            scope="Direct dispatch costs; randomized repeated measurement. Fixed/random use the frozen development action fraction, final cost parity must be measured.",
        )
    np.savez(root / "active-measurements.npz", **raw)
    save(root / "active-results.json", report)
    save("docs/semantic-perception/cycle-8-active-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"selection": select, "final": final}[a.stage](a.root)
