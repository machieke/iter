"""Calibration-only probability fits and development-only threshold locks."""

import argparse
import json

import numpy as np

from perception.contracts import UNKNOWN, digest

from .cycle4_corpus import save
from .cycle5_extract import Cache, Data
from .cycle5_metrics import cosine, labeled, ratio_interval


def features(scores, rows, aliases):
    features = []
    best = []
    candidate_indices = []
    for score, row in zip(scores, rows):
        indices = sorted(aliases.get(row["expression"], []))
        candidate_indices.append(indices)
        if not indices:
            features.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            best.append(-1)
            continue
        values = score[indices]
        order = np.argsort(-values, kind="stable")
        top = values[order]
        p = np.exp((values - values.max()) / 0.1)
        p /= p.sum()
        entropy = -float(p @ np.log(np.maximum(p, 1e-12))) / np.log(max(len(p), 2))
        features.append(
            [
                float(top[0]),
                float(top[0] - top[1]) if len(top) > 1 else 1.0,
                entropy,
                np.log1p(len(top)),
                float(top[:5].mean()),
                float(values.std()),
            ]
        )
        best.append(indices[int(order[0])])
    return np.array(features), np.array(best), candidate_indices


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit_logistic(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not len(x):
        raise ValueError("No calibration examples")
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    w = np.zeros(design.shape[1])
    penalty = np.eye(len(w))
    penalty[0, 0] = 1e-6
    for _ in range(60):
        p = sigmoid(design @ w)
        h = (design.T * (p * (1 - p))) @ design + penalty
        step = np.linalg.solve(h, design.T @ (p - y) + penalty @ w)
        w -= step
        if np.max(abs(step)) < 1e-8:
            break
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist(), l2=1.0)


def predict(fit, x):
    return sigmoid(
        np.column_stack(
            [np.ones(len(x)), (x - np.array(fit["mean"])) / np.array(fit["scale"])]
        )
        @ np.array(fit["weights"])
    )


def policies(x, fit):
    empty = x[:, 3] == 0
    result = dict(
        logistic=predict(fit, x),
        max_similarity=np.clip((1 - x[:, 0]) / 2, 0, 1),
        margin=np.clip(1 - x[:, 1], 0, 1),
        entropy=np.clip(x[:, 2], 0, 1),
        neighborhood=np.clip((1 - x[:, 4]) / 2, 0, 1),
        lexical_availability=empty.astype(float),
    )
    return {name: np.where(empty, 1.0, value) for name, value in result.items()}


def correct_labels(best, rows, inventory):
    return np.array(
        [i >= 0 and inventory[i]["id"] in r["targets"] for i, r in zip(best, rows)]
    )


def thresholds(score, confidence, correct, rows, alias_available):
    unknown = np.array([r["target"] == UNKNOWN for r in rows])
    hard = alias_available
    candidates = []
    for threshold in np.linspace(0, 1, 101):
        positive = (score >= threshold) & hard
        precision = float(unknown[positive].mean()) if positive.any() else 0.0
        recall = (
            float(positive[unknown & hard].mean()) if (unknown & hard).any() else 0.0
        )
        if positive.any() and precision >= 0.8:
            candidates.append((recall, precision, float(threshold)))
    chosen = max(candidates) if candidates else (0.0, None, 1.01)
    u = chosen[2]
    accepted_unknown = (score >= u) | ~hard
    known_candidates = []
    for t in np.linspace(0, 1, 101):
        accepted = (confidence >= t) & hard & ~accepted_unknown
        error = 1 - float(correct[accepted].mean()) if accepted.any() else 1.0
        coverage = float(accepted[~unknown].mean()) if (~unknown).any() else 0.0
        if accepted.any() and error <= 0.05:
            known_candidates.append((coverage, -error, float(t)))
    chosen_known = max(known_candidates) if known_candidates else (0.0, None, 1.01)
    return dict(
        unknown_threshold=u,
        known_threshold=chosen_known[2],
        development_aliased_recall=chosen[0],
        development_aliased_precision=chosen[1],
        development_known_coverage=chosen_known[0],
        development_selective_error=-chosen_known[1]
        if chosen_known[1] is not None
        else None,
        unknown_feasible=bool(candidates),
        known_feasible=bool(known_candidates),
    )


def proper(
    scores, rows, inventory, indices, unknown_probability, temperature, details=False
):
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    nll = []
    brier = []
    confidence = []
    correct = []
    for i, (row, ids) in enumerate(zip(rows, indices)):
        raw = scores[i, ids] / temperature
        p = np.exp(raw - raw.max()) if len(raw) else np.array([])
        if len(p):
            p = p / p.sum() * (1 - unknown_probability[i])
        p = np.append(p, unknown_probability[i] if len(ids) else 1.0)
        acceptable = [
            j for j, k in enumerate(ids) if k in {lookup[g] for g in row["targets"]}
        ]
        if row["target"] == UNKNOWN:
            acceptable = [len(ids)]
        mass = p[acceptable].sum() if acceptable else 0.0
        target = np.zeros(len(p))
        if acceptable:
            target[acceptable] = 1 / len(acceptable)
        nll.append(-np.log(max(mass, 1e-12)))
        brier.append(float(np.sum((p - target) ** 2)))
        winner = int(np.argmax(p))
        confidence.append(float(p[winner]))
        correct.append(winner in acceptable)
    ece = 0.0
    bins = np.minimum((np.array(confidence) * 10).astype(int), 9)
    for index in range(10):
        use = bins == index
        if use.any():
            ece += use.mean() * abs(
                np.mean(np.array(correct)[use]) - np.mean(np.array(confidence)[use])
            )
    result = dict(
        set_valued_nll=float(np.mean(nll)),
        brier_uniform_acceptable_labels=float(np.mean(brier)),
        ece10=float(ece),
        brier_convention="Squared probability error against uniform mass over acceptable labels; NLL uses sum acceptable probability",
        prior_shift_correction=False,
    )
    if details:
        result.update(nll_rows=nll, brier_rows=brier)
    return result


def lock_model(root, old_root, model):
    data = Data(root)
    selection = json.loads((data.root / f"selection-{model}.json").read_text())
    cache = Cache(data, model, selection["selected"], old_root)
    p = cache.get(range(len(data.rows), len(data.items)))
    cal = data.split("calibration")
    dev = data.split("development")
    cr = labeled([data.rows[i] for i in cal], data.inventory)
    dr = labeled([data.rows[i] for i in dev], data.inventory)
    cs = cosine(cache.get(cal), p)
    ds = cosine(cache.get(dev), p)
    cx, cb, ci = features(cs, cr, data.aliases)
    dx, db, di = features(ds, dr, data.aliases)
    available = cx[:, 3] > 0
    unknown = np.array([r["target"] == UNKNOWN for r in cr])
    unknown_fit = fit_logistic(cx[available], unknown[available])
    correct_fit = fit_logistic(cx, correct_labels(cb, cr, data.inventory))
    cp = policies(cx, unknown_fit)
    dp = policies(dx, unknown_fit)
    confidence = predict(correct_fit, dx)
    correct = correct_labels(db, dr, data.inventory)
    results = {
        name: thresholds(score, confidence, correct, dr, dx[:, 3] > 0)
        for name, score in dp.items()
    }
    # Primary method fixed by development hard-unknown recall, then precision, then name.
    selected = min(
        results,
        key=lambda name: (
            -results[name]["development_aliased_recall"],
            -(results[name]["development_aliased_precision"] or 0),
            name,
        ),
    )
    temperatures = {
        str(t): proper(cs, cr, data.inventory, ci, cp[selected], t)["set_valued_nll"]
        for t in (0.01, 0.03, 0.1, 0.3, 1.0)
    }
    temperature = float(min(temperatures, key=temperatures.get))
    report = dict(
        model=model,
        space_id=cache.identity["space_id"],
        selection_hash=digest(selection),
        calibration_hash=digest([r["id"] for r in cr]),
        development_hash=digest([r["id"] for r in dr]),
        unknown_fit=unknown_fit,
        correctness_fit=correct_fit,
        policies=results,
        selected_policy=selected,
        temperatures=temperatures,
        temperature=temperature,
        final_labels_opened=False,
        features=[
            "maximum_similarity",
            "margin",
            "normalized_entropy",
            "log_candidate_count",
            "top5_neighborhood_mean",
            "candidate_similarity_dispersion",
        ],
        prototype_dispersion="Unavailable for definition-only primary calibration; no fabricated training dispersion",
        fixed_unknown_threshold_control=0.8,
    )
    save(data.root / f"calibration-{model}.json", report)
    print("CALIBRATED", model, selected, results[selected], flush=True)


def evaluate_policy(score, confidence, correct, rows, available, lock):
    unknown = np.array([r["target"] == UNKNOWN for r in rows])
    aliased = np.array([r.get("unknown_kind") == "aliased_unknown" for r in rows])
    predicted_unknown = (score >= lock["unknown_threshold"]) | ~available
    accepted = (confidence >= lock["known_threshold"]) & available & ~predicted_unknown
    hard_positive = predicted_unknown & available
    result = dict(
        aliased_recall=ratio_interval(predicted_unknown & aliased, aliased, rows),
        aliased_precision=ratio_interval(hard_positive & aliased, hard_positive, rows),
        unknown_precision=ratio_interval(
            predicted_unknown & unknown, predicted_unknown, rows
        ),
        unknown_recall=ratio_interval(predicted_unknown & unknown, unknown, rows),
        known_coverage=ratio_interval(accepted & ~unknown, ~unknown, rows),
        selective_error=ratio_interval(accepted & ~correct, accepted, rows),
        accepted=int(accepted.sum()),
        abstained=int((~accepted & ~predicted_unknown).sum()),
        stratum_unknown_rates={
            s: float(
                predicted_unknown[[r.get("unknown_kind") == s for r in rows]].mean()
            )
            for s in sorted({r.get("unknown_kind") for r in rows})
        },
    )

    def meets(name, target, lower=True):
        item = result[name]
        envelope = item["conservative_envelope"]
        return (
            envelope is not None
            and (envelope[0] >= target if lower else envelope[1] <= target)
            and item["value"] is not None
            and all(
                g["adequate"]
                and g["interval"] is not None
                and (
                    g["interval"][0] >= target if lower else g["interval"][1] <= target
                )
                for g in item["groups"].values()
            )
        )

    def gate(requirements):
        # A missing precision/risk subgroup is inconclusive, never evidence of safety.
        # An adequately supported failure on another necessary condition still fails.
        adequate = lambda item: (
            item["value"] is not None
            and all(g["adequate"] for g in item["groups"].values())
        )
        if all(meets(*rule) for rule in requirements):
            return "PASS"
        if any(
            adequate(result[name]) and not meets(name, target, lower)
            for name, target, lower in requirements
        ):
            return "FAIL"
        return "INCONCLUSIVE"

    result["aliased_unknown_gate"] = gate(
        [("aliased_recall", 0.7, True), ("aliased_precision", 0.8, True)]
    )
    result["known_grounding_gate"] = gate(
        [("known_coverage", 0.2, True), ("selective_error", 0.05, False)]
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    a = p.parse_args()
    lock_model(a.root, a.old_root, a.model)
