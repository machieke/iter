"""Bounded role assignment with explicit UNKNOWN and defeasible typed factors."""

import itertools
import math
import time
from .semantic_selection import compatibility


def role_assignment(groups, scores, method="joint", width=8):
    """groups contain up to eight registered alternatives for each parser role.

    Structural validity fixes role heads; identity hypotheses never induce equality.
    Exact enumeration is admitted below 4096 assignments; larger frames use beam8.
    """
    started = time.perf_counter()
    options = [[None, *g[:8]] for g in groups]

    def unary(row):
        return 0.0 if row is None else float(scores[row["id"]])

    def pair(a, b):
        if a is None or b is None:
            return 0.0
        kind, w = compatibility(a, b)
        # Shared arguments are legal; duplicate role fillers are not identity merges.
        return 0.25 * w if kind not in {"DUPLICATE", "SHARED_ARGUMENT"} else 0.1

    def value(chosen):
        return sum(map(unary, chosen)) + sum(
            pair(a, b) for i, a in enumerate(chosen) for b in chosen[i + 1 :]
        )

    total = math.prod(map(len, options))
    expansions = 0
    if method == "independent":
        best = [max(g, key=unary) for g in options]
        expansions = sum(map(len, options))
        solver = "independent"
    elif total <= 4096:
        best = None
        best_score = -float("inf")
        for candidate in itertools.product(*options):
            v = value(candidate)
            expansions += 1
            if v > best_score:
                best, best_score = list(candidate), v
        best = best or []
        solver = "exact"
    else:
        beam = [(0.0, [])]
        for group in options:
            next_beam = []
            for previous, chosen in beam:
                for r in group:
                    next_beam.append(
                        (
                            previous + unary(r) + sum(pair(r, x) for x in chosen),
                            chosen + [r],
                        )
                    )
                    expansions += 1
            beam = sorted(next_beam, key=lambda x: -x[0])[:width]
        best = beam[0][1] if beam else []
        solver = "beam"
    return best, dict(
        solver=solver,
        objective=value(best),
        expansions=expansions,
        possible_assignments=total,
        approximation_gap=0.0 if solver == "exact" else None,
        convergence="exact" if solver == "exact" else "bounded",
        seconds=time.perf_counter() - started,
        missing=sum(x is None for x in best),
        width=width,
    )
