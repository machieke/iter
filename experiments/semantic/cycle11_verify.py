"""Deterministic publication checks for fresh refits and corpus reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle8_corpus import sha


def compare(original, fresh, output, kind):
    original, fresh = Path(original), Path(fresh)
    records = []
    if kind == "fits":
        for path in sorted(original.glob("*.npz")):
            other = fresh / path.name
            with (
                np.load(path, allow_pickle=False) as a,
                np.load(other, allow_pickle=False) as b,
            ):
                assert a.files == b.files
                for key in a.files:
                    x, y = a[key], b[key]
                    assert x.shape == y.shape
                    numeric = np.issubdtype(x.dtype, np.number)
                    drift = float(np.max(np.abs(x - y))) if numeric and x.size else 0.0
                    equal = (
                        bool(np.allclose(x, y, atol=1e-10, rtol=0))
                        if numeric
                        else bool(np.array_equal(x, y))
                    )
                    assert equal, (path.name, key, drift)
                    records.append(
                        dict(file=path.name, array=key, max_abs=drift, equal=equal)
                    )
    else:
        for dataset in ["component", "role"]:
            lock = json.loads((original / f"{dataset}-data-lock.json").read_text())
            for name, expected in lock["artifacts"].items():
                path = fresh / name
                mode = path.stat().st_mode & 0o777
                if mode == 0:
                    path.chmod(0o600)
                try:
                    actual = sha(path)
                finally:
                    path.chmod(mode)
                assert actual == expected, (name, actual, expected)
                records.append(dict(file=name, sha256=actual, equal=True))
    result = dict(
        status="PASS",
        kind=kind,
        original=str(original),
        fresh=str(fresh),
        records=records,
        maximum_drift=max((r.get("max_abs", 0) for r in records), default=0),
        environment="Fresh detached code checkout; reused pinned environment, assets and training cache; no independent reinstall",
    )
    save(Path(output), result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["fits", "corpus"], required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--fresh", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    compare(a.original, a.fresh, a.output, a.kind)
