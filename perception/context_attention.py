"""Bounded native attention adapter; activation is neither truth nor evidence."""

from __future__ import annotations

from collections import defaultdict

from .atom_pipeline import AtomPipeline
from .atomspace import identity


def argument_nodes(expression):
    """Follow scalar IDs inside n-ary role values; expression heads are not nodes."""

    def leaves(value):
        if isinstance(value, list):
            for child in value[1:]:
                yield from leaves(child)
        elif value != "UNKNOWN":
            yield value

    return {node for arg in expression[2:] for node in leaves(arg[2])}


def spread(space, context, message_id, policy="graph", max_hops=2, fanout=8, limit=64):
    if (
        policy not in {"graph", "local"}
        or not 0 <= max_hops <= 2
        or not 1 <= fanout <= 8
        or not 1 <= limit <= 64
    ):
        raise ValueError("Unadmitted attention bounds")
    messages = {a[1]: a for a in space.atoms("Message") if a[2] == context}
    if message_id not in messages:
        raise ValueError("Attention source must belong to context")
    current = messages[message_id]
    claims = AtomPipeline(space).current_claims(context)
    graph, seeds = defaultdict(set), set()
    for claim in claims:
        aid = claim["assertion"][1]
        refs = argument_nodes(claim["expression"])
        for ref in refs:
            graph[ref].add(aid)
            graph[aid].add(ref)
        if claim["assertion"][2] == message_id:
            seeds.add(aid)
    eligible = set(graph)
    scores = {}
    for record in space.atoms("Proposal"):
        if record[2] != "ATTENTION" or record[3] not in messages:
            continue
        old = messages[record[3]]
        if old[6] >= current[6]:
            continue
        node, score, _ = record[4]
        if node in eligible:
            value = score * 0.8 ** (current[6] - old[6])
            scores[node] = max(scores.get(node, 0), value)
    for node in sorted(seeds)[:limit]:
        scores[node] = 1.0
    frontier = [(s, 1.0, 0) for s in sorted(seeds)[:limit]]
    visited, hops, traversed = set(), {}, 0
    while frontier:
        node, score, depth = frontier.pop(0)
        if node in visited:
            continue
        visited.add(node)
        hops[node] = depth
        if policy == "local" or depth >= max_hops:
            continue
        for neighbor in sorted(graph[node])[:fanout]:
            traversed += 1
            if neighbor not in scores and len(scores) >= limit:
                continue
            candidate = 0.5 * score
            scores[neighbor] = max(scores.get(neighbor, 0), candidate)
            if neighbor not in visited:
                frontier.append((neighbor, candidate, depth + 1))
    selected = sorted(scores, key=lambda x: (-scores[x], x))[:limit]
    atoms = [
        [
            "Proposal",
            identity("attention", context, message_id, policy, node),
            "ATTENTION",
            message_id,
            [node, scores[node], hops.get(node, -1)],
            "ACTIVATION_NOT_TRUTH",
        ]
        for node in selected
    ]
    return atoms, dict(
        policy=policy,
        seeds=len(seeds),
        nodes=len(atoms),
        traversed=traversed,
        max_hops=max_hops,
        fanout=fanout,
        aggregation="max, never evidence sum",
        decay_per_hop=0.5,
        decay_per_message=0.8,
    )


def context_priority(space, context):
    messages = {a[1]: a for a in space.atoms("Message") if a[2] == context}
    if not messages:
        return 0.0
    latest = max(messages.values(), key=lambda a: a[6])[1]
    claims = AtomPipeline(space).current_claims(context)
    active = {c["assertion"][1] for c in claims}
    active.update(node for c in claims for node in argument_nodes(c["expression"]))
    values = [
        a[4][1]
        for a in space.atoms("Proposal")
        if a[2] == "ATTENTION" and a[3] == latest and a[4][0] in active
    ]
    return sum(sorted(values, reverse=True)[:8])
