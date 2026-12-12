"""Reversible identity ranking with selected antecedents and typed compatibility."""

from .identity_ranking import rank_candidates, choose_candidate


def rank(row, prior, vectors, links, policy, bound, selected=None, top_k=8):
    selected = set(selected or [])
    universe = (
        [r for r in prior if r["id"] in selected]
        if policy in {"selected", "joint"}
        else prior
    )
    base = (
        "lexical" if policy == "selected" else "fused" if policy == "joint" else policy
    )
    ranking, cost = rank_candidates(row, universe, vectors, links, base, bound, top_k)
    if policy == "joint":
        byid = {r["id"]: r for r in universe}
        for candidate in ranking:
            other = byid[candidate[0]]
            overlap = any(
                max(a, c) < min(b, d)
                for a, b in row["components"]
                for c, d in other["components"]
            )
            candidate[1] += 0.2 * candidate[5] - 0.5 * float(overlap)
        ranking.sort(key=lambda c: (-c[1], c[0]))
    cost.update(
        policy=policy,
        universe_scanned=len(prior),
        selected_filter=len(universe),
        permanent_merges=0,
    )
    return ranking, choose_candidate(ranking, base), cost
