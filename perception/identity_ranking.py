"""Uncalibrated bounded candidate ranking and reversible selection rules."""


def rank_candidates(
    row, prior, vectors, learned_links, policy="deferred", bound=32, top_k=8
):
    bounded = prior[-bound:]
    # Retrieval-assisted lexical matches beyond recency: within the same total bound.
    long = [r for r in prior[:-bound] if r["lexical"] == row["lexical"]][-8:]
    candidates = (
        (long + bounded)[-bound:] if not long else long + bounded[: bound - len(long)]
    )
    scored = []
    import numpy as np

    for r in candidates:
        lexical = float(r["lexical"] == row["lexical"])
        compatible = float(
            r["number"] == row["number"]
            and (
                row["entity_type"] == "UNKNOWN"
                or r["entity_type"] in {"UNKNOWN", row["entity_type"]}
            )
        )
        contextual = 0.0
        if row["id"] in vectors and r["id"] in vectors:
            contextual = float(
                np.asarray(vectors[row["id"]], dtype=np.float64)
                @ np.asarray(vectors[r["id"]], dtype=np.float64)
            )
        learned = float(r["id"] in learned_links.get(row["id"], ()))
        scores = {
            "none": 0.0,
            "lexical": lexical,
            "contextual": contextual,
            "learned": learned,
            "graph": compatible * lexical,
            "fused": lexical + contextual + learned + 0.1 * compatible,
            "immediate": lexical + 0.2 * compatible,
            "strict": lexical * compatible,
            "deferred": lexical + contextual + learned + 0.1 * compatible,
        }
        scored.append(
            [
                r["id"],
                scores[policy],
                lexical,
                contextual,
                learned,
                compatible,
            ]
        )
    scored.sort(key=lambda r: (-r[1], r[0]))
    return scored[:top_k], dict(
        retrieved=len(candidates),
        scanned=len(prior),
        bound=bound,
        graph_scope="Native registration compatibility; no independent support",
        calibrated=False,
    )


def choose_candidate(candidates, policy):
    selected = None
    if candidates and policy != "none":
        first = candidates[0]
        margin = first[1] - (candidates[1][1] if len(candidates) > 1 else 0)
        if policy in {"lexical", "strict", "immediate"}:
            accepted = first[2] == 1 and (policy != "strict" or first[5] == 1)
        elif policy == "learned":
            accepted = first[4] == 1
        elif policy == "contextual":
            accepted = first[3] >= 0.8 and margin >= 0.05
        else:
            accepted = (
                (first[2] == 1 or first[4] == 1) and first[5] == 1 and margin >= 0.1
            )
        if accepted:
            selected = first[0]
    return selected
