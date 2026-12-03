"""Exact three-seed 50k admission from development gains and measured fit costs."""

import json
import time
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle5_extract import Cache, Data
from .cycle6_extract import MODES


def run(root=".semantic/cycle-7"):
    root = Path(root)
    data = Data(".semantic/cycle-5")
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    metrics = json.loads((root / "map-development-metrics.json").read_text())
    registry = json.loads((root / "map-registry.json").read_text())
    deadline = json.loads((root / "numerical-tier.json").read_text())["deadline_epoch"]
    report = dict(
        directions={},
        scope="All three exact seeds, development only; no partial 50k cells or substituted model families",
    )
    consumed = 0
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            groups = {}
            for view in ("native", "conditioned"):
                for n in (5000, 10000):
                    cells = [
                        metrics[
                            f"{source}-{target}-{n}-{seed}-selected-symmetric/{view}"
                        ]["global_mrr"]
                        for seed in range(3)
                    ]
                    groups[n, view] = float(np.mean(cells))
            view = max(("native", "conditioned"), key=lambda v: groups[10000, v])
            gain = groups[10000, view] - groups[5000, view]
            coverage = {}
            for m in (source, target):
                for seed in range(3):
                    ids = data.order(seed)[:50000].tolist()
                    coverage[f"{m}/{seed}"] = sum(i in caches[m].completed for i in ids)
            complete = all(n == 50000 for n in coverage.values())
            previous = sum(
                v["seconds"]
                for v in registry.values()
                if v["identity"]["source"] == source
                and v["identity"]["target"] == target
                and v["identity"]["n"] == 10000
            )
            forecast = previous * 5 * 1.5 + 180
            enough = consumed + forecast + 1800 < deadline - time.time()
            status = (
                "ADMITTED"
                if gain >= 0.01 and complete and enough
                else (
                    "QUALITY_STOP"
                    if gain < 0.01
                    else "EXACT_CACHE_BLOCKED" if not complete else "RESOURCE_BLOCKED"
                )
            )
            if status == "ADMITTED":
                consumed += forecast
            report["directions"][f"{source}-{target}"] = dict(
                status=status,
                development_view=view,
                development_5000=groups[5000, view],
                development_10000=groups[10000, view],
                gain=gain,
                threshold=0.01,
                exact_cache_coverage=coverage,
                three_seed_forecast_seconds=forecast,
                available_seconds=deadline - time.time(),
                reserved_final_numerical_seconds=1800,
            )
    save(root / "expansion-admission.json", report)
    save("docs/semantic-perception/cycle-7-expansion-admission.json", report)


if __name__ == "__main__":
    run()
