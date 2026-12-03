"""Grouped uncertainty for the same total-cost ratio used by cost gates."""

import numpy as np


def cost_saving(treatment, reference, rows, family=1, repetitions=2000):
    a, b = np.asarray(treatment, float), np.asarray(reference, float)
    if (
        a.shape != b.shape
        or a.shape != (len(rows),)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or (a < 0).any()
        or (b <= 0).any()
        or not len(rows)
    ):
        raise ValueError(
            "Complete finite paired nonnegative costs and positive references required"
        )
    report = dict(
        estimate=1 - float(a.sum() / b.sum()),
        observations=len(rows),
        repetitions=repetitions,
        seed=7,
        family=family,
        estimand="One minus ratio of total treatment/reference costs; same point and bootstrap estimand",
        groups={},
    )
    for grouping in ("document", "expression"):
        names = sorted({r[grouping] for r in rows})
        lookup = {name: i for i, name in enumerate(names)}
        groups = np.array([lookup[r[grouping]] for r in rows])
        sums_a = np.bincount(groups, weights=a, minlength=len(names))
        sums_b = np.bincount(groups, weights=b, minlength=len(names))
        draws = np.random.default_rng(7).multinomial(
            len(names), np.full(len(names), 1 / len(names)), repetitions
        )
        samples = 1 - (draws @ sums_a) / (draws @ sums_b)
        report["groups"][grouping] = dict(
            groups=len(names),
            nominal=np.quantile(samples, [0.025, 0.975]).tolist(),
            adjusted=np.quantile(
                samples, [0.025 / family, 1 - 0.025 / family]
            ).tolist(),
            valid_replicates=repetitions,
            adequate=len(rows) >= 20 and len(names) >= 5,
        )
    return report
