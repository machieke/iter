"""One bounded evidence-interaction predicate family; support remains unknown."""

import hashlib
from pathlib import Path
import numpy as np
from .context_relations import RelationScorer, relation_rows, features
from .atomspace import identity


def evidence_features(x):
    x = np.asarray(x)
    return np.c_[x, (x[:, :64] + x[:, 64:128]) * x[:, 256:320]]


def fit(x, labels, groups, regularization, seed):
    model = RelationScorer("linear")
    x = evidence_features(x)
    model.classes = sorted({v for row in labels for v in row})
    y = np.asarray([[float(c in row) for c in model.classes] for row in labels])
    model.mean = x.mean(0)
    model.scale = np.maximum(x.std(0), 0.01)
    z = (x - model.mean) / model.scale
    names = sorted(set(groups))
    rng = np.random.default_rng(seed)
    samples = (
        np.ones(len(names))
        if seed == 0
        else rng.multinomial(len(names), np.ones(len(names)) / len(names))
    )
    by = dict(zip(names, samples))
    w = np.asarray([by[g] for g in groups])
    model.weight = np.linalg.solve(
        z.T @ (w[:, None] * z) + np.eye(x.shape[1]) * regularization,
        z.T @ (w[:, None] * y),
    )
    return model


def predict(model, x):
    z = (evidence_features(x) - model.mean) / model.scale
    scores = z @ model.weight
    return [
        [
            (model.classes[i], float(v[i]))
            for i in np.argsort(-v, kind="stable")[:2]
            if v[i] > 0
        ]
        or [("UNKNOWN", 0.0)]
        for v in scores
    ]


class EvidencePredicate:
    def __init__(self, path):
        self.model = RelationScorer.load(path)
        self.contract = identity(
            "relation-evidence-v14:462:top2-positive:unverified",
            hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        )

    def propose(self, message, doc, a, b, encoder, budget):
        if encoder is None:
            raise ValueError("Contextual relation evidence requires encoder")
        rows = [
            dict(
                r,
                dependency=doc[r["head"]].dep_
                if r.get("head") is not None
                else "UNKNOWN",
            )
            for r in [a, b]
        ]
        extra, lookup = relation_rows(message, doc, rows, [(0, 1)])
        pools, cost = encoder.encode(message.content, [*rows, *extra], budget)
        vectors = {r["id"]: v for r, v in zip([*rows, *extra], pools["mean-prefix"])}
        x = features(rows, [(0, 1)], lookup, vectors)
        labels = predict(self.model, x)[0]
        proposals = []
        for rank, (label, score) in enumerate(labels):
            expr = [
                "Relation",
                "predicate:wd:" + label if label != "UNKNOWN" else "predicate:UNKNOWN",
                ["Arg", "subject", a["id"]],
                ["Arg", "object", b["id"]],
            ]
            key = identity(
                "evidence-predicate",
                message.message_id,
                a["id"],
                b["id"],
                self.contract,
                rank,
            )
            proposals.append(
                [
                    "Proposal",
                    key,
                    "PREDICATE_ALTERNATIVES",
                    a["id"],
                    [
                        expr,
                        score,
                        "UNKNOWN",
                        "ABSTAIN",
                        self.contract,
                        message.message_id,
                        a["components"],
                        b["components"],
                        [
                            "EVIDENCE_LOCATORS_ONLY_NOT_VERIFIED",
                            *[r["components"] for r in extra],
                        ],
                        ["SCOPE", "UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN"],
                    ],
                    "UNCALIBRATED_NOT_SUPPORT",
                ]
            )
        return proposals, dict(
            cost,
            asserted=False,
            none_available=False,
            multilabel=len(labels),
            evidence_scope="Location candidates only; support and scope await independent review",
        )
