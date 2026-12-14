"""Shard/resume frozen isolated-source evaluators without changing their behavior."""

import argparse
import json
from pathlib import Path
from .cycle4_corpus import save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["roles", "components"], required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    from . import cycle14_roles as roles, cycle14_components as components

    module = roles if a.kind == "roles" else components
    original = module.cohort
    selected = []

    def cohort(*args, **kwargs):
        full = original(*args, **kwargs)
        selected.extend(full[a.start : a.stop])
        return full[a.start : a.stop]

    module.cohort = cohort
    module.run("final" if a.kind == "roles" else "regression", a.output)
    save(
        Path(a.output) / "execution-subset.json",
        dict(
            kind=a.kind,
            start=a.start,
            stop=a.stop,
            sources=[r["id"] for r in selected],
            semantic_implementation="99c49f0a036cf2b516ab267a0c027b57882d8ce4",
            scope="Same frozen isolated-source evaluator and unchanged hypotheses, features, scores, thresholds, native pair cap and denominators. Only execution partition changes.",
        ),
    )
    print(
        json.dumps(
            dict(completed=len(selected), kind=a.kind, start=a.start, stop=a.stop)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
