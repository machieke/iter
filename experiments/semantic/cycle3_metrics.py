"""Array-based retrieval, open-set calibration and paired group uncertainty."""

from __future__ import annotations

import numpy as np

from perception.contracts import digest

from .cycle3_corpus import bucket


def targets(rows, inventory):
    lookup = {r["id"]: i for i, r in enumerate(inventory)}
    return np.array([lookup.get(r["target"], len(inventory)) for r in rows])


def candidate_mask(rows, inventory, gated=False, calibration=False):
    mask = np.ones((len(rows), len(inventory) + 1), dtype=bool)
    if gated:
        for i, row in enumerate(rows):
            allowed = set(row["candidate_ids"])
            mask[i, :-1] = [r["id"] in allowed for r in inventory]
    if calibration:
        # Test-time inventory definitions for reserved concepts/expressions may
        # not contribute even as negative calibration candidates.
        allowed = [
            bucket(r["id"], 50) != 0
            and not any(bucket(a, 40) == 0 for a in r["aliases"])
            for r in inventory
        ]
        mask[:, :-1] &= np.asarray(allowed)
    return mask


def retrieval_rows(scores, rows, inventory, gated=False):
    scores = np.asarray(scores)
    y = targets(rows, inventory)
    known = y < len(inventory)
    mask = candidate_mask(rows, inventory, gated)[:, :-1]
    visible = np.where(mask, scores, -np.inf)
    best = np.argmax(visible, axis=1)
    gold = np.full(len(rows), -np.inf)
    gold[known] = visible[np.where(known)[0], y[known]]
    eligible = known & np.isfinite(gold)
    ranks = np.full(len(rows), np.inf)
    # Stable lexical ordering for exactly tied scores.
    ranks[eligible] = 1 + np.sum(
        (visible[eligible] > gold[eligible, None])
        | (
            (visible[eligible] == gold[eligible, None])
            & (np.arange(len(inventory))[None, :] < y[eligible, None])
        ),
        axis=1,
    )
    return {
        "known": known,
        "mrr": np.where(known, 1 / ranks, np.nan),
        "correct": np.where(known, best == y, np.nan),
        "ranks": ranks,
        "best": best,
    }


def rank_summary(scores, rows, inventory, gated=False):
    r = retrieval_rows(scores, rows, inventory, gated)
    if not r["known"].any():
        return {
            "known_count": 0,
            "known_mrr": None,
            "known_accuracy": None,
            "recall_at_1": None,
            "recall_at_5": None,
            "recall_at_10": None,
        }
    return {
        "known_count": int(r["known"].sum()),
        "known_mrr": float(np.nanmean(r["mrr"])),
        "known_accuracy": float(np.nanmean(r["correct"])),
        **{
            "recall_at_" + str(k): float(np.mean(r["ranks"][r["known"]] <= k))
            for k in (1, 5, 10)
        },
    }


def paired_interval(a, b, groups, seed=0, repetitions=1000):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        return None
    keys = np.asarray(groups)[valid]
    delta = (a - b)[valid]
    names, inverse = np.unique(keys, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(names), size=(repetitions, len(names)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return {
        "difference": float(delta.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "groups": len(names),
        "observations": len(delta),
        "repetitions": repetitions,
        "seed": seed,
        "method": "paired cluster bootstrap, observation-weighted",
    }


def fit_temperature(scores, rows, inventory, gated, identity):
    y = targets(rows, inventory)
    mask = candidate_mask(rows, inventory, gated, calibration=True)
    # A query whose gold concept is excluded from fitting cannot supply a label
    # for the remaining alternatives. Exclude it rather than relabel it unknown.
    keep = mask[np.arange(len(rows)), y]
    scores = np.asarray(scores, dtype=float)[keep]
    mask = mask[keep]
    y = y[keep]
    if not len(y):
        raise ValueError("No valid calibration observations")
    observed = scores[mask[:, :-1]]
    mean = float(observed.mean()) if len(observed) else 0.0
    scale = max(float(observed.std()), 1e-6) if len(observed) else 1.0
    x = np.concatenate([(scores - mean) / scale, np.zeros((len(scores), 1))], axis=1)
    weights = np.array([1.0, 0.0])
    regularization = 0.001

    def objective(w, derivatives=False):
        logits = x * w[0]
        logits[:, -1] += w[1]
        logits = np.where(mask, logits, -np.inf)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        p = ex / ex.sum(1, keepdims=True)
        logp = shifted - np.log(ex.sum(1, keepdims=True))
        loss = -logp[np.arange(len(y)), y].mean() + regularization * np.sum(w * w) / 2
        if not derivatives:
            return loss, p
        ex1 = (p * x).sum(1)
        unknown = p[:, -1]
        grad = (
            np.array(
                [
                    (ex1 - x[np.arange(len(y)), y]).mean(),
                    (unknown - (y == len(inventory))).mean(),
                ]
            )
            + regularization * w
        )
        h = np.array(
            [
                [((p * x * x).sum(1) - ex1**2).mean(), (-ex1 * unknown).mean()],
                [(-ex1 * unknown).mean(), (unknown * (1 - unknown)).mean()],
            ]
        ) + regularization * np.eye(2)
        return loss, grad, h

    for iteration in range(80):
        loss, g, h = objective(weights, True)
        if np.max(abs(g)) < 1e-7:
            break
        direction = np.linalg.solve(h, g)
        step = 1.0
        while step > 1e-9:
            candidate = weights - step * direction
            candidate[0] = max(candidate[0], 0.0)
            if objective(candidate)[0] < loss:
                weights = candidate
                break
            step *= 0.5
        else:
            break
    result = {
        "score_mean": mean,
        "score_scale": scale,
        "weights": weights.tolist(),
        "gated": gated,
        "identity": identity,
        "training_ids_hash": digest([r["id"] for r, k in zip(rows, keep) if k]),
        "samples": len(y),
        "excluded_reserved_targets": int((~keep).sum()),
        "unknown_count": int((y == len(inventory)).sum()),
        "regularization": regularization,
        "iterations": iteration + 1,
        "objective": float(objective(weights)[0]),
    }
    result["calibration_id"] = "cycle3-calibration:" + digest(result)
    return result


def probabilities(scores, rows, inventory, calibrator, identity):
    if identity != calibrator["identity"]:
        raise ValueError("Calibration representation/transform/policy mismatch")
    x = (np.asarray(scores, dtype=float) - calibrator["score_mean"]) / calibrator[
        "score_scale"
    ]
    logits = np.concatenate(
        [x * calibrator["weights"][0], np.full((len(x), 1), calibrator["weights"][1])],
        axis=1,
    )
    mask = candidate_mask(rows, inventory, calibrator["gated"])
    logits = np.where(mask, logits, -np.inf)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def binary_metrics(scores, positive):
    scores, positive = np.asarray(scores), np.asarray(positive, dtype=bool)
    if not positive.any() or positive.all():
        return {"auroc": None, "average_precision": None}
    # Threshold-group ties, including an explicit empty accepted set.
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    y = positive[order]
    ends = np.r_[np.where(s[:-1] != s[1:])[0], len(s) - 1]
    tp = np.cumsum(y)[ends]
    fp = np.cumsum(~y)[ends]
    tpr = np.r_[0, tp / y.sum()]
    fpr = np.r_[0, fp / (~y).sum()]
    ap = np.sum(np.diff(tpr) * tp / (tp + fp))
    return {
        "auroc": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)),
        "average_precision": float(ap),
    }


def probability_summary(p, rows, inventory):
    y = targets(rows, inventory)
    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == y
    unknown = y == len(inventory)
    pred_unknown = pred == len(inventory)
    f1 = []
    for label in np.union1d(y, pred):
        tp = np.sum((pred == label) & (y == label))
        fp = np.sum((pred == label) & (y != label))
        fn = np.sum((pred != label) & (y == label))
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    ece = 0.0
    for lo in np.arange(10) / 10:
        m = (confidence >= lo) & (
            (confidence < lo + 0.1) if lo < 0.9 else (confidence <= 1)
        )
        if m.any():
            ece += m.mean() * abs(confidence[m].mean() - correct[m].mean())
    risks = []
    for threshold in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        accepted = (confidence >= threshold) & ~pred_unknown
        risks.append(
            {
                "threshold": threshold,
                "coverage": float(accepted.mean()),
                "risk": float((~correct[accepted]).mean()) if accepted.any() else None,
            }
        )
    nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))
    return {
        "samples": len(y),
        "accuracy": float(correct.mean()),
        "macro_f1": float(np.mean(f1)),
        "known_accuracy": float(correct[~unknown].mean()) if (~unknown).any() else None,
        "nll": float(nll.mean()),
        "brier": float(
            (np.sum(p * p, axis=1) - 2 * p[np.arange(len(y)), y] + 1).mean()
        ),
        "ece": float(ece),
        "unknown_precision": float(unknown[pred_unknown].mean())
        if pred_unknown.any()
        else None,
        "unknown_recall": float(pred_unknown[unknown].mean())
        if unknown.any()
        else None,
        "false_grounding_rate": float((~pred_unknown[unknown]).mean())
        if unknown.any()
        else None,
        "confident_false_grounding_rate": float(
            ((~pred_unknown) & (confidence >= 0.8))[unknown].mean()
        )
        if unknown.any()
        else None,
        "wrong_known_sense_rate": float(((pred != y) & ~pred_unknown)[~unknown].mean())
        if (~unknown).any()
        else None,
        "unknown_detection": binary_metrics(p[:, -1], unknown),
        "risk_coverage": risks,
    }
