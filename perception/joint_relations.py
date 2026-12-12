"""Evidence-located, unverified predicate alternatives for one lazy directed pair."""

import hashlib
from pathlib import Path
import numpy as np
from .context_relations import RelationScorer, relation_rows, features
from .atomspace import identity


class PredicateEvidence:
    def __init__(self, path, mode="linear"):
        if mode not in {"linear", "prototype", "event", "evidence"}:
            raise ValueError("Unknown predicate feature contract")
        self.model = RelationScorer.load(path)
        self.mode = mode
        self.contract = identity(
            "predicate-evidence-v1",
            mode,
            hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        )

    def propose(self, message, doc, a, b, encoder, budget):
        if encoder is None:
            raise ValueError("Predicate evidence requires contextual encoder")
        rows = [
            dict(
                r,
                dependency=doc[r["head"]].dep_
                if r.get("head") is not None
                else "UNKNOWN",
            )
            for r in [a, b]
        ]
        auxiliary, lookup = relation_rows(message, doc, rows, [(0, 1)])
        required = [*rows, *auxiliary]
        outputs, cost = encoder.encode(message.content, required, budget)
        vectors = {r["id"]: v for r, v in zip(required, outputs["mean-prefix"])}
        x = features(rows, [(0, 1)], lookup, vectors)
        if self.mode == "event":
            x[:, :256] = 0
        elif self.mode == "evidence":
            x[:, :256] *= (1 - 0.5 * np.abs(x[:, 384]))[:, None]
        label, score = self.model.predict(x)[0]
        expr = [
            "Relation",
            "predicate:wd:" + label,
            ["Arg", "subject", a["id"]],
            ["Arg", "object", b["id"]],
        ]
        key = identity(
            "lazy-predicate", message.message_id, a["id"], b["id"], self.contract
        )
        return [
            [
                "Proposal",
                key,
                "PREDICATE_ALTERNATIVES",
                a["id"],
                [
                    expr,
                    float(score),
                    "UNKNOWN",
                    "ABSTAIN",
                    self.contract,
                    message.message_id,
                    a["components"],
                    b["components"],
                ],
                "UNCALIBRATED_NOT_SUPPORT",
            ]
        ], dict(
            cost, predicate_score=float(score), asserted=False, none_available=False
        )
