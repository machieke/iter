"""Multi-gold endpoints and paired document/expression bootstrap, seed 7."""

from collections import defaultdict
from statistics import NormalDist

import numpy as np

from perception.contracts import UNKNOWN
from perception.representations import unit

from .cycle4_metrics import balanced_weights, rank_rows, ranked_summary


def labeled(rows, inventory):
    known = {p["id"] for p in inventory}
    result = []
    for row in rows:
        gold = sorted(set(row.get("senses", [row.get("concept")])) & known)
        result.append(row | dict(target=gold[0] if gold else UNKNOWN, targets=gold))
    return result


def cosine(query, prototypes):
    return (
        unit(np.asarray(query, dtype=np.float64))
        @ unit(np.asarray(prototypes, dtype=np.float64)).T
    )


def ranks(scores, rows, inventory, gated=False):
    # Frozen inventory order must implement the preregistered concept-ID tie break.
    if [p["id"] for p in inventory] != sorted(p["id"] for p in inventory):
        order = np.argsort([p["id"] for p in inventory])
        result = rank_rows(scores[:, order], rows, [inventory[i] for i in order], gated)
        result["best"] = np.array(
            [order[i] if i < len(order) else len(order) for i in result["best"]]
        )
        return result
    return rank_rows(scores, rows, inventory, gated)


def summarize(scores, rows, inventory):
    return {
        name: ranked_summary(ranks(scores, rows, inventory, gated), rows)
        for name, gated in [("ungated", False), ("alias_gated", True)]
    }


def paired(a, b, rows, metric="mean", family=1, repetitions=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    valid = np.isfinite(a) & np.isfinite(b)
    ids = np.flatnonzero(valid)
    values = (a - b)[ids]
    sub = [rows[i] for i in ids]
    if not len(ids):
        return dict(status="INCONCLUSIVE", reason="No scored observations")
    point = float(np.mean(values))
    if metric == "macro":
        w, _ = balanced_weights(sub, np.ones(len(sub), bool))
        point = float(values @ w) if w.any() else None
    report = dict(
        estimate=point,
        observations=len(ids),
        repetitions=repetitions,
        seed=7,
        family=family,
        groups={},
    )
    for grouping in ("document", "expression"):
        names = sorted({r[grouping] for r in sub})
        lookup = {name: i for i, name in enumerate(names)}
        g = np.array([lookup[r[grouping]] for r in sub])
        rng = np.random.default_rng(7)
        draws = rng.multinomial(
            len(names), np.full(len(names), 1 / len(names)), size=repetitions
        )
        if metric != "macro":
            sums = np.bincount(g, weights=values, minlength=len(names))
            counts = np.bincount(g, minlength=len(names))
            sample = (draws @ sums) / (draws @ counts)
        elif grouping == "expression":
            by = []
            for name in names:
                ix = np.array([i for i, r in enumerate(sub) if r["expression"] == name])
                ss = [sub[i] for i in ix]
                weights, _ = balanced_weights(ss, np.ones(len(ss), bool))
                by.append(float(values[ix] @ weights) if weights.any() else np.nan)
            by = np.array(by)
            okay = np.isfinite(by)
            denom = draws[:, okay].sum(1)
            sample = np.divide(
                draws[:, okay] @ by[okay],
                denom,
                out=np.full(repetitions, np.nan),
                where=denom > 0,
            )
        else:
            cells = sorted({(r["expression"], r["target"]) for r in sub})
            cl = {c: i for i, c in enumerate(cells)}
            counts = np.zeros((len(names), len(cells)))
            sums = np.zeros_like(counts)
            for i, r in enumerate(sub):
                c = cl[(r["expression"], r["target"])]
                counts[g[i], c] += 1
                sums[g[i], c] += values[i]
            n = draws @ counts
            s = draws @ sums
            means = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
            expression_cells = defaultdict(list)
            for c, (expression, _) in enumerate(cells):
                expression_cells[expression].append(c)
            totals = np.zeros(repetitions)
            eligible = np.zeros(repetitions)
            for ix in expression_cells.values():
                present = (n[:, ix] > 0).sum(1)
                good = present >= 2
                totals += np.where(
                    good, means[:, ix].sum(1) / np.maximum(present, 1), 0
                )
                eligible += good
            sample = np.divide(
                totals, eligible, out=np.full(repetitions, np.nan), where=eligible > 0
            )
        finite = sample[np.isfinite(sample)]
        report["groups"][grouping] = dict(
            groups=len(names),
            nominal=(
                np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None
            ),
            adjusted=(
                np.quantile(finite, [0.025 / family, 1 - 0.025 / family]).tolist()
                if len(finite)
                else None
            ),
            valid_replicates=len(finite),
            adequate=len(ids) >= 20 and len(names) >= 5 and point is not None,
        )
    return report


def gate(comparison, margin=0):
    groups = comparison.get("groups", {})
    if not groups or not all(g["adequate"] and g["adjusted"] for g in groups.values()):
        return "INCONCLUSIVE"
    return "PASS" if all(g["adjusted"][0] > margin for g in groups.values()) else "FAIL"


def ratio_interval(numerator, denominator, rows, repetitions=2000, family=1):
    if family < 1:
        raise ValueError("Positive multiplicity family required")
    numerator = np.asarray(numerator, float)
    denominator = np.asarray(denominator, float)
    value = float(numerator.sum() / denominator.sum()) if denominator.sum() else None
    groups = {}
    for grouping in ("document", "expression"):
        names = sorted({r[grouping] for r in rows})
        lookup = {name: i for i, name in enumerate(names)}
        g = np.array([lookup[r[grouping]] for r in rows])
        rng = np.random.default_rng(7)
        draws = rng.multinomial(
            len(names), np.full(len(names), 1 / len(names)), size=repetitions
        )
        a = draws @ np.bincount(g, weights=numerator, minlength=len(names))
        b = draws @ np.bincount(g, weights=denominator, minlength=len(names))
        samples = a[b > 0] / b[b > 0]
        support = len({rows[i][grouping] for i in np.flatnonzero(denominator)})
        groups[grouping] = dict(
            interval=(
                np.quantile(samples, [0.025 / family, 1 - 0.025 / family]).tolist()
                if len(samples)
                else None
            ),
            denominator_groups=support,
            adequate=bool(denominator.sum() >= 20 and support >= 5),
        )
    n = float(denominator.sum())
    wilson = None
    if n:
        z = NormalDist().inv_cdf(1 - 0.025 / family)
        center = (value + z * z / (2 * n)) / (1 + z * z / n)
        half = (
            z * np.sqrt(value * (1 - value) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        )
        wilson = [max(0.0, float(center - half)), min(1.0, float(center + half))]
    bounds = [g["interval"] for g in groups.values() if g["interval"] is not None] + (
        [wilson] if wilson else []
    )
    return dict(
        value=value,
        family=family,
        confidence_scope="Bonferroni-adjusted grouped bounds and Wilson reference",
        denominator=int(n),
        groups=groups,
        wilson_iid_reference=wilson,
        conservative_envelope=(
            [min(b[0] for b in bounds), max(b[1] for b in bounds)] if bounds else None
        ),
    )
