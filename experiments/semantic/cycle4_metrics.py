"""Sense-balanced retrieval and grouped uncertainty without geometry-as-probability."""

from collections import defaultdict

import numpy as np

from perception.contracts import UNKNOWN, digest

from .cycle3_metrics import binary_metrics


def mask_for(rows, inventory, gated):
    if not gated:
        return np.ones((len(rows), len(inventory)), dtype=bool)
    aliases = defaultdict(set)
    for i, prototype in enumerate(inventory):
        for alias in prototype["aliases"]:
            aliases[alias].add(i)
    mask = np.zeros((len(rows), len(inventory)), dtype=bool)
    for i, row in enumerate(rows):
        mask[i, list(aliases[row["expression"]])] = True
    return mask


def rank_rows(scores, rows, inventory, gated=False):
    scores = np.asarray(scores)
    if scores.shape != (len(rows), len(inventory)) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and match rows/inventory")
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    mask = mask_for(rows, inventory, gated)
    visible = np.where(mask, scores, -np.inf)
    known = np.array([r["target"] != UNKNOWN for r in rows])
    nonzero = np.any(scores != 0, axis=1)
    ranks, correct = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    margins = np.full(len(rows), np.nan)
    best = np.argmax(visible, axis=1)
    best = np.where(mask.any(1) & nonzero, best, len(inventory))
    for i, row in enumerate(rows):
        if not known[i]:
            continue
        gold = [lookup[g] for g in row.get("targets", [row["target"]]) if g in lookup]
        if not gold:
            raise ValueError("Known label missing from inventory")
        candidates = [g for g in gold if mask[i, g]] if nonzero[i] else []
        alternatives = visible[i].copy()
        alternatives[gold] = -np.inf
        if candidates and np.isfinite(alternatives).any():
            margins[i] = max(visible[i, candidates]) - np.max(alternatives)
        rank = min(
            (
                1
                + np.sum(
                    (visible[i] > visible[i, g])
                    | ((visible[i] == visible[i, g]) & (np.arange(len(inventory)) < g))
                )
                for g in candidates
            ),
            default=np.inf,
        )
        ranks[i] = rank
        correct[i] = best[i] in gold
    return dict(
        known=known,
        ranks=ranks,
        correct=correct,
        mrr=1 / ranks,
        best=best,
        margin=margins,
    )


def balanced_weights(rows, known):
    cells = defaultdict(lambda: defaultdict(list))
    for i, (row, valid) in enumerate(zip(rows, known)):
        if valid:
            # Canonical acceptable known sense, never a withheld first annotation
            # when a later acceptable annotation is the known target.
            cells[row["expression"]][row["target"]].append(i)
    cells = {e: senses for e, senses in cells.items() if len(senses) >= 2}
    weights = np.zeros(len(rows))
    for senses in cells.values():
        for indices in senses.values():
            weights[indices] = 1 / (len(cells) * len(senses) * len(indices))
    return weights, dict(
        expressions=len(cells),
        senses=sum(map(len, cells.values())),
        observations=int(np.count_nonzero(weights)),
    )


def summary(scores, rows, inventory, gated=False):
    values = rank_rows(scores, rows, inventory, gated)
    return ranked_summary(values, rows)


def ranked_summary(values, rows):
    """Aggregate already ranked observations without repeating dense retrieval."""
    known = values["known"]
    weights, groups = balanced_weights(rows, known)
    return dict(
        known_count=int(known.sum()),
        known_accuracy=float(np.nanmean(values["correct"])) if known.any() else None,
        known_mrr=float(np.nanmean(values["mrr"])) if known.any() else None,
        sense_balanced_accuracy=float(np.nansum(values["correct"] * weights))
        if weights.any()
        else None,
        balanced_groups=groups,
        mean_gold_minus_best_alternative=float(np.nanmean(values["margin"]))
        if np.isfinite(values["margin"]).any()
        else None,
        margin_observations=int(np.isfinite(values["margin"]).sum()),
        **{
            f"recall_at_{k}": float(np.mean(values["ranks"][known] <= k))
            if known.any()
            else None
            for k in (1, 5, 10)
        },
    )


def interval(a, b, rows, metric="mean", group="document", repetitions=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    valid = np.isfinite(a) & np.isfinite(b)
    indices = np.where(valid)[0]
    if not len(indices):
        return None
    labels = sorted({rows[i][group] for i in indices})
    groups = {label: [] for label in labels}
    for i in indices:
        groups[rows[i][group]].append(i)

    def estimate(ids):
        if metric == "sense-balanced":
            sub = [rows[i] for i in ids]
            weights, _ = balanced_weights(sub, np.ones(len(ids), bool))
            return (
                float(np.sum((a[ids] - b[ids]) * weights)) if weights.any() else np.nan
            )
        return float(np.mean(a[ids] - b[ids]))

    estimate_value = estimate(indices)
    rng = np.random.default_rng(0)
    samples = []
    # Repeated expression draws are separate bootstrap units. Grouping a
    # concatenated sample by the original expression ID would collapse duplicate
    # draws and underweight their multiplicity in the macro statistic.
    expression_values = (
        np.array([estimate(np.array(groups[label])) for label in labels])
        if metric == "sense-balanced" and group == "expression"
        else None
    )
    for _ in range(repetitions):
        selected = rng.integers(len(labels), size=len(labels))
        if expression_values is not None:
            values = expression_values[selected]
            samples.append(
                float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            )
        else:
            ids = np.concatenate([groups[labels[j]] for j in selected])
            samples.append(estimate(ids))
    samples = np.asarray(samples)
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return None
    low, high = np.quantile(samples, [0.025, 0.975])
    lo6, hi6 = np.quantile(samples, [0.05 / 12, 1 - 0.05 / 12])
    return dict(
        difference=estimate_value,
        low=float(low),
        high=float(high),
        family6_low=float(lo6),
        family6_high=float(hi6),
        groups=len(groups),
        observations=len(indices),
        repetitions=repetitions,
        valid_replicates=len(samples),
        method="paired cluster bootstrap; sense/expressions reweighted in each replicate"
        if metric == "sense-balanced"
        else "paired cluster bootstrap",
        group=group,
    )


def open_features(scores, mask):
    visible = np.where(mask, scores, -1e3)
    k = min(5, visible.shape[1])
    top = np.sort(np.partition(visible, -k, axis=1)[:, -k:], axis=1)
    # Neighborhood mean is a simple inventory-density proxy, not a population density.
    count = mask.sum(1)
    top = np.where(top > -999, top, 0)
    return np.column_stack(
        [
            top[:, -1],
            top[:, -1] - (top[:, -2] if k > 1 else 0),
            top.sum(1) / np.maximum(np.minimum(count, k), 1),
            np.log1p(count),
            np.ones(len(scores)),
        ]
    )


def fit_calibration(scores, rows, inventory, gated, identity):
    scores = np.asarray(scores, float)
    mask = mask_for(rows, inventory, gated)
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    y = np.array([lookup.get(r["target"], len(inventory)) for r in rows])
    known = y < len(inventory)
    usable = known.copy()
    usable[known] &= mask[np.where(known)[0], y[known]]
    # Known-class temperature is fitted without unknown examples; uncertainty is
    # subsequently calibrated with a joint feature-based binary classifier.
    best = (np.inf, 1.0)
    for temperature in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        z = np.where(mask[usable], scores[usable] * temperature, -np.inf)
        z -= z.max(1, keepdims=True)
        loss = (
            float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(z)), y[usable]]))
            if len(z)
            else np.inf
        )
        if loss < best[0]:
            best = (loss, temperature)
    x = open_features(scores, mask)
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    mean[-1] = 0
    scale[-1] = 1
    x = (x - mean) / scale
    target = (~known).astype(float)
    w = np.zeros(x.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p - target) / len(x) + 0.01 * w
        h = (x.T * (p * (1 - p))) @ x / len(x) + 0.01 * np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    result = dict(
        identity=identity,
        gated=gated,
        temperature=best[1],
        feature_mean=mean.tolist(),
        feature_scale=scale.tolist(),
        open_weights=w.tolist(),
        training_hash=digest([r["id"] for r in rows]),
        calibration_labels_hash=digest(
            [[r["id"], r["target"], r.get("targets")] for r in rows]
        ),
        unknown_count=int((~known).sum()),
        features=[
            "maximum",
            "margin",
            "top5_inventory_density",
            "log_candidate_count",
            "intercept",
        ],
        regularization=0.01,
    )
    result["calibration_id"] = "cycle4-calibration:" + digest(result)
    return result


def probabilities(scores, rows, inventory, calibrator, identity):
    if calibrator["identity"] != identity:
        raise ValueError("Calibration identity mismatch")
    if calibrator["calibration_id"] != "cycle4-calibration:" + digest(
        {k: v for k, v in calibrator.items() if k != "calibration_id"}
    ):
        raise ValueError("Calibration content integrity mismatch")
    mask = mask_for(rows, inventory, calibrator["gated"])
    x = (open_features(scores, mask) - calibrator["feature_mean"]) / calibrator[
        "feature_scale"
    ]
    unknown = 1 / (1 + np.exp(-np.clip(x @ calibrator["open_weights"], -30, 30)))
    unknown = np.where(mask.any(1), unknown, 1.0)
    z = np.where(mask, np.asarray(scores, float) * calibrator["temperature"], -np.inf)
    maximum = np.max(z, axis=1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0)
    exp = np.exp(z - maximum)
    p = exp / np.maximum(exp.sum(1, keepdims=True), 1e-300)
    return np.column_stack([p * (1 - unknown[:, None]), unknown])


def probability_summary(
    p, rows, inventory, threshold=0.8, unknown_threshold=None, decision_eligible=None
):
    lookup = {r["id"]: i for i, r in enumerate(inventory)}
    y = np.array([lookup.get(r["target"], len(inventory)) for r in rows])
    unknown = y == len(inventory)
    pred = p.argmax(1)
    confidence = p.max(1)
    if unknown_threshold is not None:
        pred = np.where(
            p[:, -1] >= unknown_threshold, len(inventory), p[:, :-1].argmax(1)
        )
        confidence = p[np.arange(len(p)), pred]
    correct = pred == y
    for i, row in enumerate(rows):
        if row.get("targets") and not unknown[i]:
            correct[i] = pred[i] in {lookup[t] for t in row["targets"] if t in lookup}
    pu = pred == len(inventory)
    eligible = (
        np.ones(len(rows), bool)
        if decision_eligible is None
        else np.asarray(decision_eligible, bool)
    )
    accepted = (~pu) & (confidence >= threshold) & eligible
    ece = 0.0
    edges = np.linspace(0, 1, 11)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        use = (confidence >= lo) & (confidence < hi if i < 9 else confidence <= hi)
        if use.any():
            ece += use.mean() * abs(confidence[use].mean() - correct[use].mean())
    risks = []
    for t in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, threshold):
        take = (~pu) & (confidence >= t) & eligible
        risks.append(
            dict(
                threshold=t,
                coverage=float(take.mean()),
                known_commitment_coverage=float(take[~unknown].mean())
                if (~unknown).any()
                else None,
                selective_error=float((~correct[take]).mean()) if take.any() else None,
            )
        )
    f1 = []
    for label in np.union1d(y, pred):
        tp = np.sum((pred == label) & (y == label))
        denominator = np.sum(pred == label) + np.sum(y == label)
        f1.append(2 * tp / denominator)
    return dict(
        samples=len(rows),
        zero_compatibility_abstentions=int((~eligible).sum()),
        accuracy=float(correct.mean()),
        macro_f1_canonical_label=float(np.mean(f1)),
        proper_score_target="first acceptable in-inventory label; accuracy accepts any annotated in-inventory label",
        decision_thresholds=dict(known=threshold, unknown=unknown_threshold),
        unknown_precision=float(unknown[pu].mean()) if pu.any() else None,
        unknown_recall=float(pu[unknown].mean()) if unknown.any() else None,
        known_commitment_coverage=float(accepted[~unknown].mean())
        if (~unknown).any()
        else None,
        selective_error=float((~correct[accepted]).mean()) if accepted.any() else None,
        confident_false_grounding=float(accepted[unknown].mean())
        if unknown.any()
        else None,
        nll=float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
        brier=float(np.mean(np.sum(p * p, axis=1) - 2 * p[np.arange(len(y)), y] + 1)),
        ece=float(ece),
        unknown_detection=binary_metrics(p[:, -1], unknown),
        risk_coverage=risks,
    )
