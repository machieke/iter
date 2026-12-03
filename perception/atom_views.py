"""Bounded native-view candidate reuse, with symbolic identity owned by PeTTa."""

import hashlib
from pathlib import Path

import numpy as np

from .atomspace import identity, variable as V


def read_vector(atom, width=1024):
    vector = np.load(Path(atom[4]), allow_pickle=False)
    if (
        vector.shape != (width,)
        or vector.dtype != np.float32
        or not np.isfinite(vector).all()
    ):
        raise ValueError("Immutable native vector shape/precision mismatch")
    if hashlib.sha256(vector.astype("<f4").tobytes()).hexdigest() != atom[5]:
        raise ValueError("Immutable native vector checksum mismatch")
    return vector.astype(np.float64)


def retrieve_candidates(
    space, message, current_views, contract_id, budget, fanout=32, top_k=8
):
    """Prior active observations may propose candidates, never new independent support."""
    if not 1 <= fanout <= 32 or not 1 <= top_k <= 8:
        raise ValueError("Native view neighborhood exceeds admitted bounds")
    prior = space.query(
        [
            ",",
            ["View", V("v"), V("o"), contract_id, V("path"), V("sha")],
            ["Occurrence", V("o"), V("m"), V("parts"), V("surface"), V("offset")],
            [
                "Message",
                V("m"),
                message.conversation_id,
                V("source"),
                V("time"),
                V("text"),
                V("seq"),
            ],
        ],
        [
            ["View", V("v"), V("o"), contract_id, V("path"), V("sha")],
            V("m"),
            V("time"),
            V("text"),
        ],
    )
    active = set(
        space.query(
            [",", ["Evidence", V("e"), V("m"), V("o")], ["Active", V("e")]], V("m")
        )
    )
    selected = [
        (v, m)
        for v, m, t, text in prior
        if m != message.message_id
        and m in active
        and t <= message.timestamp
        and text != message.content
    ][:fanout]
    reference = {}
    for atom in space.atoms("Reference"):
        reference.setdefault(atom[1], set()).add(atom[2])
    types = {}
    for atom in space.atoms("Hypothesis"):
        if atom[3] != "UNKNOWN" and atom[5] == "UNCALIBRATED_SCORE":
            types.setdefault(atom[2], set()).add(atom[3])
    candidates = []
    for atom, mid in selected:
        budget.check()
        concepts = set().union(
            *(types.get(ref, set()) for ref in reference.get(atom[2], set()))
        )
        if concepts:
            candidates.append((atom, read_vector(atom), concepts))
    additions = []
    queried = 0
    for atom in current_views:
        if atom[3] != contract_id or atom[2] not in reference:
            continue
        budget.check()
        query = read_vector(atom)
        queried += 1
        rankings = []
        for prior_atom, vector, concepts in candidates:
            score = float(
                query @ vector / (np.linalg.norm(query) * np.linalg.norm(vector))
            )
            for concept in concepts:
                rankings.append((-score, concept, prior_atom[1]))
        for negative, concept, provenance in sorted(rankings)[:top_k]:
            for ref in reference[atom[2]]:
                hid = identity(
                    "native-view-hypothesis", ref, concept, atom[1], provenance
                )
                additions.extend(
                    [
                        [
                            "Hypothesis",
                            hid,
                            ref,
                            concept,
                            -negative,
                            "UNCALIBRATED_VECTOR_SCORE",
                            message.message_id,
                        ],
                        [
                            "Annotation",
                            hid,
                            "PRIOR_VIEW",
                            provenance,
                            "NOT_INDEPENDENT_EVIDENCE",
                        ],
                    ]
                )
    return additions, dict(
        prior_views=len(candidates),
        queried_occurrences=queried,
        fanout=fanout,
        top_k=top_k,
        additional_query_forwards=0,
        posterior=False,
        permanent_promotions=0,
        interpretation="Native cosine proposes candidates only; no vector similarity merges referents",
    )
