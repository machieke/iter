"""Leakage checks and metrics shared by the small smoke run and larger corpora."""

from __future__ import annotations

import numpy as np

from .contracts import UNKNOWN, digest

BASELINES = {
    "B0": "lexical lookup",
    "B1": "single-model contextual retrieval",
    "B2": "single-model retrieval plus symbolic relationships",
    "B3": "independent multi-model score fusion without alignment",
    "B4": "multi-model aligned retrieval",
    "B5": "alignment plus revisable working memory",
    "B6": "alignment, working memory, PLN and anytime refinement",
}


def validate_splits(
    rows, group_keys=("expression", "template_id", "concept_id", "domain")
):
    seen = {}
    identifiers = set()
    for row in rows:
        split = row["split"]
        if split not in {"train", "calibration", "evaluation"}:
            raise ValueError("Unknown split: " + split)
        if row["id"] in identifiers:
            raise ValueError("Duplicate observation ID")
        identifiers.add(row["id"])
        checks = [("sentence", digest(row["text"]))] + [
            (key, row[key]) for key in group_keys
        ]
        for key in checks:
            if key in seen and seen[key] != split:
                raise ValueError("Split leakage for " + str(key))
            seen[key] = split
    return {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "calibration", "evaluation")
    }


def classification_metrics(probabilities, labels, bins=10, abstention_threshold=0.8):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("Metrics require nonempty paired predictions and labels")
    predicted, confidence, losses, briers, reciprocal_ranks = [], [], [], [], []
    for row, label in zip(probabilities, labels):
        if (
            not row
            or any(not np.isfinite(p) or p < 0 for p in row.values())
            or not np.isclose(sum(row.values()), 1)
        ):
            raise ValueError("Predictions must be normalized probabilities")
        ordered = sorted(row, key=lambda c: (-row[c], c))
        predicted.append(ordered[0])
        confidence.append(row[ordered[0]])
        losses.append(-np.log(max(row.get(label, 0), 1e-12)))
        briers.append(
            sum((row.get(c, 0) - float(c == label)) ** 2 for c in set(row) | {label})
        )
        reciprocal_ranks.append(
            1 / (ordered.index(label) + 1) if label in ordered else 0
        )
    correct = np.array([a == b for a, b in zip(predicted, labels)])
    confidence = np.asarray(confidence)
    ece = 0.0
    for index in range(bins):
        mask = (confidence >= index / bins) & (
            confidence < (index + 1) / bins if index < bins - 1 else confidence <= 1
        )
        if mask.any():
            ece += float(
                mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
            )
    f1 = []
    for label in sorted(set(labels) | set(predicted)):
        tp = sum(p == label and y == label for p, y in zip(predicted, labels))
        fp = sum(p == label and y != label for p, y in zip(predicted, labels))
        fn = sum(p != label and y == label for p, y in zip(predicted, labels))
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    accepted = confidence >= abstention_threshold
    unknown_mask = np.array([label == UNKNOWN for label in labels])
    return {
        "samples": len(labels),
        "accuracy": float(correct.mean()),
        "macro_f1": float(np.mean(f1)),
        "negative_log_likelihood": float(np.mean(losses)),
        "brier_score": float(np.mean(briers)),
        "expected_calibration_error": ece,
        "mrr": float(np.mean(reciprocal_ranks)),
        "coverage": float(accepted.mean()),
        "selective_accuracy": float(correct[accepted].mean())
        if accepted.any()
        else None,
        "unknown_recall": float(
            np.mean([p == UNKNOWN for p, m in zip(predicted, unknown_mask) if m])
        )
        if unknown_mask.any()
        else None,
    }


def bootstrap_accuracy(probabilities, labels, seed=0, repetitions=500):
    rng = np.random.default_rng(seed)
    correct = np.array(
        [
            sorted(p, key=lambda c: (-p[c], c))[0] == label
            for p, label in zip(probabilities, labels)
        ],
        dtype=float,
    )
    if not len(correct):
        raise ValueError("Cannot bootstrap empty predictions")
    samples = [
        rng.choice(correct, size=len(correct), replace=True).mean()
        for _ in range(repetitions)
    ]
    return {
        "low": float(np.quantile(samples, 0.025)),
        "high": float(np.quantile(samples, 0.975)),
        "seed": seed,
        "repetitions": repetitions,
        "method": "example bootstrap; not domain generalization",
    }


def soft_target_metrics(probabilities, targets):
    if not probabilities or len(probabilities) != len(targets):
        raise ValueError("Expected paired probability and target distributions")
    cross_entropy, brier = [], []
    for prediction, target in zip(probabilities, targets):
        for distribution in (prediction, target):
            if (
                not distribution
                or any(not np.isfinite(v) or v < 0 for v in distribution.values())
                or not np.isclose(sum(distribution.values()), 1)
            ):
                raise ValueError("Expected normalized finite distributions")
        cross_entropy.append(
            -sum(
                value * np.log(max(prediction.get(c, 0), 1e-12))
                for c, value in target.items()
            )
        )
        brier.append(
            sum(
                (prediction.get(c, 0) - target.get(c, 0)) ** 2
                for c in set(prediction) | set(target)
            )
        )
    return {
        "samples": len(targets),
        "cross_entropy": float(np.mean(cross_entropy)),
        "brier_to_target": float(np.mean(brier)),
    }


def paired_group_interval(first, second, groups, seed=0, repetitions=1000):
    """Mean paired loss difference with whole expressions resampled together."""
    if not first or not (len(first) == len(second) == len(groups)):
        raise ValueError("Expected paired losses and group IDs")
    differences = np.asarray(first) - np.asarray(second)
    unique = sorted(set(groups))
    indices = {g: np.where(np.array(groups) == g)[0] for g in unique}
    rng = np.random.default_rng(seed)
    samples = [
        float(
            differences[
                np.concatenate(
                    [indices[g] for g in rng.choice(unique, len(unique), replace=True)]
                )
            ].mean()
        )
        for _ in range(repetitions)
    ]
    return {
        "mean_difference": float(differences.mean()),
        "low": float(np.quantile(samples, 0.025)),
        "high": float(np.quantile(samples, 0.975)),
        "groups": len(unique),
        "seed": seed,
        "repetitions": repetitions,
        "method": "paired expression bootstrap; all stages retained",
    }


def selective_risk(probabilities, labels, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("Expected paired predictions and labels")
    results = []
    for threshold in thresholds:
        accepted = []
        for p, label in zip(probabilities, labels):
            winner = sorted(p, key=lambda c: (-p[c], c))[0]
            if winner != UNKNOWN and p[winner] >= threshold:
                accepted.append(winner == label)
        results.append(
            {
                "threshold": threshold,
                "known_coverage": len(accepted) / len(labels),
                "known_risk": 1 - float(np.mean(accepted)) if accepted else None,
                "accepted": len(accepted),
            }
        )
    return results
