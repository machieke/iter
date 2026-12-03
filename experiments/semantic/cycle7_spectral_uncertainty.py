"""Grouped uncertainty for energy in fixed training principal subspaces."""

from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle5_extract import Cache, Data
from .cycle6_extract import MODES
from .cycle7_alignment import spectrum


def run(root=".semantic/cycle-7"):
    root = Path(root)
    data = Data(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    report = dict(
        scope="2000 source/expression clustered replicates, seed 7; fixed original training means and principal subspaces. These are uncertainty intervals for projected energy, not refitted eigenspectrum/effective-rank confidence intervals.",
        cells={},
    )
    for n in (5000, 10000):
        ids = data.order(0)[:n].tolist()
        rows = [data.rows[i] for i in ids]
        for model in range(3):
            spec = spectrum(root, model, n, 0)
            x = np.asarray(caches[model].get(ids), float) - spec.mean
            projected = x @ spec.basis
            energy = np.column_stack(
                [
                    np.sum(projected[:, :width] ** 2, axis=1)
                    for width in (1, 64, 128, 256, 512, 1024)
                ]
            )
            cell = {}
            for grouping in ("document", "expression"):
                groups = [r.get(grouping, r["id"]) for r in rows]
                names = sorted(set(groups))
                lookup = {v: i for i, v in enumerate(names)}
                g = np.array([lookup[v] for v in groups])
                counts = np.bincount(g, minlength=len(names))
                sums = np.column_stack(
                    [
                        np.bincount(g, weights=energy[:, i], minlength=len(names))
                        for i in range(6)
                    ]
                )
                rng = np.random.default_rng(7)
                draws = rng.multinomial(
                    len(names), np.full(len(names), 1 / len(names)), size=2000
                )
                sample = draws @ sums
                total = sample[:, -1]
                fractions = sample[:, :-1] / total[:, None]
                trace = total / (draws @ counts)
                cell[grouping] = dict(
                    groups=len(names),
                    trace_energy_interval=np.quantile(trace, [0.025, 0.975]).tolist(),
                    retained_energy_intervals={
                        str(width): np.quantile(
                            fractions[:, i], [0.025, 0.975]
                        ).tolist()
                        for i, width in enumerate((1, 64, 128, 256, 512))
                    },
                )
            report["cells"][f"{model}-{n}-0"] = cell
            save(root / "spectral-uncertainty.json", report)
            print(model, n, flush=True)
    save("docs/semantic-perception/cycle-7-spectral-uncertainty.json", report)


if __name__ == "__main__":
    run()
