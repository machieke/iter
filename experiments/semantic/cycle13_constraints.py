"""Authored nonneutral optimization diagnostics, never independent graph accuracy."""

import argparse
from pathlib import Path
import numpy as np
from perception.semantic_selection import optimize
from perception.joint_constraints import role_assignment
from .cycle4_corpus import save


def run(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        u = rng.normal(size=12)
        m = rng.choice([-0.75, 0, 0.2, 0.3], size=(12, 12))
        m = np.triu(m, 1)
        m += m.T
        exact, ec = optimize(u, m, 4, "exact")
        for method in ["independent", "greedy", "beam", "joint"]:
            ids, cost = optimize(u, m, 4, method)
            results.append(
                dict(
                    seed=seed,
                    method=method,
                    objective=cost["objective"],
                    exact=ec["objective"],
                    gap=ec["objective"] - cost["objective"],
                    expansions=cost["expansions"],
                    seconds=cost["seconds"],
                    edges=int(np.count_nonzero(m) // 2),
                )
            )
    roles = []
    for count in [2, 4, 8]:
        groups = [
            [
                dict(
                    id=f"{i}-{j}",
                    components=[[i * 5 + j, i * 5 + j + 3]],
                    kinds=["NOUN"],
                    head=i,
                )
                for j in range(3)
            ]
            for i in range(count)
        ]
        scores = {r["id"]: 1 - j * 0.1 for group in groups for j, r in enumerate(group)}
        for method in ["independent", "joint"]:
            chosen, receipt = role_assignment(groups, scores, method)
            roles.append(
                dict(
                    groups=count,
                    method=method,
                    receipt=receipt,
                    selected=[r["id"] if r else None for r in chosen],
                )
            )
    save(
        out / "results.json",
        dict(
            selection=results,
            roles=roles,
            scope="Authored structural assignments, no semantic accuracy inference",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.output)
