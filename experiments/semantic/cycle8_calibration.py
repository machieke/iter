"""Calibration-only fits, development-only decisions and conservative open-set gates."""

import argparse
from pathlib import Path

import numpy as np

from .cycle3_metrics import binary_metrics
from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle7_metrics import ratio_interval
from .cycle7_primary import fit_logistic
from .cycle8_data import Evaluation, read
from .cycle8_evaluate import load_result

KINDS = ("temperature", "margin", "dispersion", "disagreement")


def features(result, rows, natives, kind):
    base = np.column_stack(
        [
            result["maximum_score"],
            result["gap"],
            result["entropy"],
            np.log1p([len(r["candidates"]) for r in rows]),
        ]
    )
    if kind == "temperature":
        return base[:, :1]
    if kind == "margin":
        return base[:, :2]
    if kind == "dispersion":
        return np.column_stack([base, result["dispersion"]])
    disagreement = np.mean(
        [
            natives[a]["lexical_best"] != natives[b]["lexical_best"]
            for a, b in ((0, 1), (0, 2), (1, 2))
        ],
        axis=0,
    )
    return np.column_stack([base, result["dispersion"], disagreement])


def conditional(result, temperature):
    values = result["candidate_scores"]
    valid = np.isfinite(values)
    maximum = np.max(values, axis=1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0)
    probability = np.where(
        valid, np.exp(np.clip((values - maximum) / temperature, -700, 0)), 0
    )
    total = probability.sum(1, keepdims=True)
    return np.divide(
        probability, total, out=np.zeros_like(probability), where=total > 0
    )


def probabilities(fit, result, x, kind):
    known = predict(fit["known_fit"], x)
    known = np.where(np.isfinite(result["candidate_scores"]).any(1), known, 0.0)
    candidate = conditional(result, fit["temperature"])
    confidence = (
        known * candidate.max(1)
        if kind == "temperature"
        else predict(fit["correct_fit"], x)
    )
    confidence = np.where(
        np.isfinite(result["candidate_scores"]).any(1), confidence, 0.0
    )
    return known, candidate, confidence


def select(root):
    root = Path(root)
    e = Evaluation(root)
    selection = read("retrieval-selection", root)
    rows = {
        split: [r for r in e.rows if r["split"] == split]
        for split in ("calibration", "development")
    }
    natives = {
        split: [load_result(root, split, f"native-{m}") for m in range(3)]
        for split in rows
    }
    fits = {}
    for method in selection["calibration_methods"]:
        cal, dev = (load_result(root, split, method) for split in rows)
        known = cal["known"]
        temperatures = (0.03, 0.1, 0.3, 1.0, 3.0)
        losses = {
            str(t): float(
                -np.log(
                    np.clip(
                        (conditional(cal, t) * cal["candidate_gold"]).sum(1)[known],
                        1e-12,
                        1,
                    )
                ).mean()
            )
            for t in temperatures
        }
        temperature = float(min(losses, key=lambda k: (losses[k], float(k))))
        fits[method] = {}
        for kind in KINDS:
            x = features(cal, rows["calibration"], natives["calibration"], kind)
            fit = dict(
                known_fit=fit_logistic(x, known),
                correct_fit=fit_logistic(x, np.nan_to_num(cal["correct"], nan=0)),
                temperature=temperature,
                temperature_calibration_nll=losses,
                feature_kind=kind,
                extra_query_encoders=2 if kind == "disagreement" else 0,
                relational_consistency="UNAVAILABLE: no independent lexical relation/scope gold",
            )
            dx = features(dev, rows["development"], natives["development"], kind)
            pknown, _, confidence = probabilities(fit, dev, dx, kind)
            unknown = ~dev["known"]
            alias = np.array([bool(r["candidates"]) for r in rows["development"]])
            unknown_attempts = []
            for threshold in np.linspace(0, 1, 101):
                flagged = (1 - pknown >= threshold) & alias
                tp = int(np.sum(flagged & unknown))
                precision = tp / max(1, int(flagged.sum()))
                recall = tp / max(1, int(np.sum(unknown & alias)))
                unknown_attempts.append(
                    dict(
                        threshold=float(threshold),
                        precision=precision,
                        recall=recall,
                        predicted=int(flagged.sum()),
                    )
                )
            eligible = [
                v
                for v in unknown_attempts
                if v["precision"] >= 0.8 and v["predicted"] > 0
            ]
            chosen = (
                min(eligible, key=lambda v: (-v["recall"], v["threshold"]))
                if eligible
                else dict(threshold=1.0, precision=0.0, recall=0.0, predicted=0)
            )
            selective_attempts = []
            for threshold in np.linspace(0, 1, 101):
                accepted = (
                    (confidence >= threshold)
                    & alias
                    & (1 - pknown < chosen["threshold"])
                )
                error = ~np.nan_to_num(dev["correct"], nan=0).astype(bool)
                risk = float(np.mean(error[accepted])) if accepted.any() else None
                coverage = float(
                    np.sum(accepted & dev["known"]) / max(1, dev["known"].sum())
                )
                selective_attempts.append(
                    dict(
                        threshold=float(threshold),
                        risk=risk,
                        coverage=coverage,
                        accepted=int(accepted.sum()),
                    )
                )
            eligible = [
                v
                for v in selective_attempts
                if v["accepted"] and v["risk"] <= 0.05 and v["coverage"] >= 0.2
            ]
            accepted = (
                min(eligible, key=lambda v: (-v["coverage"], v["threshold"]))
                if eligible
                else dict(threshold=1.0, risk=None, coverage=0.0, accepted=0)
            )
            fit.update(
                unknown_threshold=chosen["threshold"],
                accept_threshold=accepted["threshold"],
                development_unknown=chosen,
                development_acceptance=accepted,
                zero_acceptance_gate="FAIL",
                selection="Point feasibility on development; final gates require adjusted conservative bounds; no final prevalence tuning",
            )
            fits[method][kind] = fit
    output = dict(
        methods=fits,
        family=selection["grounding_family"],
        calibration_rows=len(rows["calibration"]),
        development_rows=len(rows["development"]),
        probability_scope="Unknown mass plus temperature-scaled alias-conditional mass; multi-gold NLL sums acceptable probability; Brier uses uniform mass over acceptable gold",
        prevalence_strata=[0.01, 0.05, 0.2, 0.5],
        exchangeability_claimed=False,
    )
    save(root / "primary-calibration.json", output)
    save("docs/semantic-perception/cycle-8-primary-calibration.json", output)


def final(root):
    root = Path(root)
    e = Evaluation(root, True)
    rows = [r for r in e.rows if r["split"] == "final"]
    lock = read("primary-calibration", root)
    natives = [load_result(root, "final", f"native-{m}") for m in range(3)]
    report = dict(
        methods={},
        family=lock["family"],
        rows=len(rows),
        unresolved_gold="UNAVAILABLE; controlled withheld/empty aliases are not unresolved ambiguity",
    )
    alias = np.array([bool(r["candidates"]) for r in rows])
    for method, methods in lock["methods"].items():
        result = load_result(root, "final", method)
        known = result["known"]
        unknown = ~known
        correct = np.nan_to_num(result["correct"], nan=0).astype(bool)
        report["methods"][method] = {}
        for kind, fit in methods.items():
            x = features(result, rows, natives, kind)
            pk, cp, confidence = probabilities(fit, result, x, kind)
            predicted_unknown = (
                (1 - pk >= fit["unknown_threshold"]) & alias & result["query_valid"]
            )
            accepted = (
                (confidence >= fit["accept_threshold"])
                & alias
                & ~predicted_unknown
                & result["query_valid"]
            )
            family = lock["family"]
            ratio = lambda a, b: ratio_interval(a, b, rows, family=family)
            recall = ratio(predicted_unknown & unknown, unknown & alias)
            precision = ratio(predicted_unknown & unknown, predicted_unknown)
            coverage = ratio(accepted & known, known)
            risk = ratio(accepted & ~correct, accepted)
            gold_mass = np.where(
                known, pk * (cp * result["candidate_gold"]).sum(1), 1 - pk
            )
            gold_count = result["candidate_gold"].sum(1)
            target = np.divide(
                result["candidate_gold"].astype(float),
                gold_count[:, None],
                out=np.zeros_like(cp),
                where=gold_count[:, None] > 0,
            )
            brier = ((pk[:, None] * cp - target) ** 2).sum(1) + (
                (1 - pk) - unknown
            ) ** 2
            missing = known & (gold_count == 0)
            brier[missing] += 1
            gold_mass[~result["query_valid"]] = 1e-12
            brier[~result["query_valid"]] = 2.0

            def bound(r, side):
                return (
                    r["conservative_envelope"][side]
                    if r["conservative_envelope"]
                    else None
                )

            unknown_pass = (
                bound(recall, 0) is not None
                and bound(precision, 0) is not None
                and bound(recall, 0) >= 0.7
                and bound(precision, 0) >= 0.8
            )
            risk_pass = (
                bound(coverage, 0) is not None
                and bound(risk, 1) is not None
                and bound(coverage, 0) >= 0.2
                and bound(risk, 1) <= 0.05
            )
            reliability = []
            for lo in np.arange(10) / 10:
                mask = (confidence >= lo) & (
                    (confidence < lo + 0.1) if lo < 0.9 else (confidence <= 1)
                )
                reliability.append(
                    dict(
                        lower=float(lo),
                        count=int(mask.sum()),
                        confidence=(
                            float(confidence[mask].mean()) if mask.any() else None
                        ),
                        accuracy=float(correct[mask].mean()) if mask.any() else None,
                    )
                )
            ece = sum(
                v["count"] / len(rows) * abs(v["confidence"] - v["accuracy"])
                for v in reliability
                if v["count"]
            )
            strata = {}
            for prevalence in lock["prevalence_strata"]:
                weights = np.where(
                    unknown,
                    prevalence / max(1, unknown.sum()),
                    (1 - prevalence) / max(1, known.sum()),
                )
                strata[str(prevalence)] = dict(
                    weighted_nll=float(
                        np.sum(weights * (-np.log(np.clip(gold_mass, 1e-12, 1))))
                    ),
                    accepted_unknown_mass=float(np.sum(weights * accepted * unknown)),
                    scope="Analytic reweighting, no threshold changes or new natural population",
                )
            report["methods"][method][kind] = dict(
                known=int(known.sum()),
                aliased_unknown=int(np.sum(unknown & alias)),
                empty_alias=int(np.sum(~alias)),
                retrieval_miss=int(missing.sum()),
                unknown_discrimination=binary_metrics((1 - pk)[alias], unknown[alias]),
                unknown_recall=recall,
                unknown_precision=precision,
                known_coverage=coverage,
                selective_risk=risk,
                accepted_unknowns=int(np.sum(accepted & unknown)),
                accepted=int(accepted.sum()),
                nll=float(-np.log(np.clip(gold_mass, 1e-12, 1)).mean()),
                brier=float(brier.mean()),
                ece=ece,
                reliability=reliability,
                risk_coverage=[
                    dict(
                        threshold=float(t),
                        accepted=int(np.sum(confidence >= t)),
                        risk=(
                            float(np.mean(~correct[confidence >= t]))
                            if np.any(confidence >= t)
                            else None
                        ),
                    )
                    for t in (0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1)
                ],
                prior_shift=strata,
                unknown_gate="PASS" if unknown_pass else "FAIL",
                grounding_gate="PASS" if risk_pass else "FAIL",
                extra_query_encoders=fit["extra_query_encoders"],
            )
    save(root / "calibration-results.json", report)
    save("docs/semantic-perception/cycle-8-calibration-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"selection": select, "final": final}[a.stage](a.root)
