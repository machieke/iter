"""Exploratory residual/displacement diagnostic on reused visibility development pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_visibility import PAIRS, fixtures


def run(root):
    root = Path(root)
    rows, _ = fixtures()
    selections = {
        m: json.loads((root / f"selection-{m}.json").read_text()) for m in range(3)
    }
    registry = json.loads((root / "fit-registry.json").read_text())
    values = {
        m: np.load(root / f"visibility-{m}-{s['selected']}.npz")
        for m, s in selections.items()
    }
    neutrals = {
        m: np.load(root / f"neutral-documents-{m}.npz")["vectors"] for m in range(3)
    }
    expression = {p[0]: i for i, p in enumerate(PAIRS)}
    neutral = {r["expression"]: i for i, r in enumerate(rows) if r["kind"] == "neutral"}
    ids = [
        i
        for i, r in enumerate(rows)
        if r["gold"] >= 0 and r["kind"] not in {"neutral", "irrelevant"}
    ]
    train_expr = set(sorted(expression, key=digest)[:10])
    select = np.array([rows[i]["expression"] in train_expr for i in ids])
    results = {}
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            name = f"primary-{source}-{target}-5000-0"
            if name not in registry:
                results[name] = dict(
                    status="BLOCKED_RESOURCE",
                    reason="Exact 5k selected map unavailable",
                )
                continue
            fit = np.load(registry[name]["path"])
            a, b = fit["linear"], fit["offset"]
            x = values[source]["queries"][ids].astype(float)
            x0 = values[source]["queries"][
                [neutral[rows[i]["expression"]] for i in ids]
            ].astype(float)
            definitions = values[target]["definitions"].astype(float)
            d0 = np.repeat(neutrals[target].astype(float), 2, axis=0)
            absolute = unit(x @ a + b) @ unit(definitions).T
            residual = unit((x - x0) @ a) @ unit(definitions - d0).T
            native_residual = (
                unit(
                    values[target]["queries"][ids]
                    - values[target]["queries"][
                        [neutral[rows[i]["expression"]] for i in ids]
                    ]
                )
                @ unit(definitions - d0).T
            )

            def correct(scores):
                return np.array(
                    [
                        float(
                            scores[
                                j,
                                2 * expression[rows[i]["expression"]] + rows[i]["gold"],
                            ]
                            > scores[
                                j,
                                2 * expression[rows[i]["expression"]]
                                + 1
                                - rows[i]["gold"],
                            ]
                        )
                        for j, i in enumerate(ids)
                    ]
                )

            candidates = {
                str(alpha): correct((1 - alpha) * absolute + alpha * residual)
                for alpha in (0.0, 0.25, 0.5, 0.75, 1.0)
            }
            alpha = max(
                candidates,
                key=lambda key: (candidates[key][select].mean(), -float(key)),
            )
            result = dict(
                status="COMPLETED",
                selected_residual_weight=float(alpha),
                selection_expressions=10,
                diagnostic_expressions=10,
                absolute_accuracy=float(candidates["0.0"][~select].mean()),
                residual_accuracy=float(candidates["1.0"][~select].mean()),
                hybrid_accuracy=float(candidates[alpha][~select].mean()),
                native_residual_accuracy=float(
                    correct(native_residual)[~select].mean()
                ),
                delta_transport_uses_offset=False,
                affine_displacement_reconstruction_max_error=float(
                    np.max(abs((x0 @ a + b) + (x - x0) @ a - (x @ a + b)))
                ),
                fitting_scope="Reuse absolute 5k affine map. No residual-specific fit or final-data feature selection",
                fit_sha256=registry[name]["sha256"],
            )
            assert result["affine_displacement_reconstruction_max_error"] <= 1e-10
            results[name] = result
    save(
        root / "residual-results.json",
        dict(
            scope="Exploratory authored visibility-development reuse, not a fresh confirmatory holdout; representations were selected using these fixtures",
            rows=len(ids),
            neutral_scope="Query neutral from matched-position intervention; document neutral retains exact head offsets and carrier but not token length",
            fresh_wsd_residual="DEFERRED: no fresh matched-neutral corpus within prioritized full-width extraction budget",
            results=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
