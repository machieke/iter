"""Bounded linear attachment and frame-role evidence from shared contextual pools."""

from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from .atomspace import identity
from .registration_lattice import ENTITY

POS = (
    "NOUN",
    "PROPN",
    "PRON",
    "NUM",
    "VERB",
    "AUX",
    "ADJ",
    "ADV",
    "ADP",
    "DET",
    "CCONJ",
    "SCONJ",
)
DEP = (
    "nsubj",
    "nsubjpass",
    "dobj",
    "obj",
    "iobj",
    "pobj",
    "attr",
    "dative",
    "agent",
    "prep",
    "advmod",
    "npadvmod",
    "nmod",
    "conj",
    "ccomp",
    "xcomp",
    "obl",
    "oprd",
    "ROOT",
    "dep",
)
CONTRACT = "role-evidence-v14:head32:syn60:context128:positive-propbank-role:attachment-domain-only"


def candidates(doc, registered, trigger):
    heads = {
        r["head"]
        for r in registered
        if r.get("head") is not None and set(r["kinds"]) & ENTITY
    }
    sentence = doc[trigger].sent
    return sorted(
        (h for h in heads if h != trigger and sentence.start <= h < sentence.end),
        key=lambda h: (abs(h - trigger), h),
    )[:32]


def token_rows(doc):
    return [
        dict(
            id="token:" + str(t.i),
            components=[[t.idx, t.idx + len(t.text)]],
            head_offset=t.idx,
        )
        for t in doc
    ]


def features(doc, pairs, token_vectors, contextual):
    values = []
    projected = (
        np.asarray(token_vectors, dtype=np.float64).reshape(len(doc), 32, 32).mean(2)
        if contextual
        else None
    )
    for trigger, head in pairs:
        t, a = doc[trigger], doc[head]
        lexical = np.zeros(16)
        for word in [t.lemma_.casefold(), t.lemma_.casefold() + ":" + a.dep_]:
            h = hashlib.sha256(word.encode()).digest()
            lexical[int.from_bytes(h[:2], "little") % 16] += 1 if h[2] % 2 else -1
        basics = [
            float(a.head.i == trigger),
            float(t.head.i == head),
            float(a.i < t.i),
            min(64, abs(a.i - t.i)) / 64,
            float(a.sent.start == t.sent.start),
            float(any(c.dep_ in {"auxpass", "nsubjpass"} for c in t.children)),
            float(a.ent_type_ != ""),
            float(a.like_num),
            float(a.lower_ in {"i", "me", "my", "we", "us"}),
            float(a.pos_ == "PRON"),
            float(t.pos_ == "VERB"),
            1.0,
        ]
        x = np.r_[
            [float(a.pos_ == p) for p in POS],
            [float(a.dep_ == d) for d in DEP],
            basics,
            lexical,
        ]
        if contextual:
            lo, hi = sorted([trigger, head])
            between = projected[lo : hi + 1].mean(0)
            x = np.r_[
                x,
                projected[trigger],
                projected[head],
                between,
                projected[trigger] * projected[head],
            ]
        values.append(x)
    width = 188 if contextual else 60
    return np.asarray(values, dtype=np.float64).reshape(len(pairs), width)


class RoleScorer:
    def __init__(
        self,
        mean,
        scale,
        weight,
        attach_weight,
        classes,
        contextual,
        regularization,
        seed,
    ):
        self.mean, self.scale, self.weight, self.attach_weight = map(
            np.asarray, (mean, scale, weight, attach_weight)
        )
        self.classes = list(map(str, classes))
        self.contextual = bool(contextual)
        self.regularization = float(regularization)
        self.seed = int(seed)
        self.contract = identity(
            CONTRACT,
            self.contextual,
            self.regularization,
            self.seed,
            self.classes,
            hashlib.sha256(
                b"".join(
                    v.astype("<f8").tobytes()
                    for v in [self.mean, self.scale, self.weight, self.attach_weight]
                )
            ).hexdigest(),
        )

    @classmethod
    def fit(cls, x, labels, groups, contextual, regularization, seed):
        classes = sorted({v for ls in labels for v in ls})
        names = sorted(set(groups))
        rng = np.random.default_rng(seed)
        counts = (
            np.ones(len(names))
            if seed == 0
            else rng.multinomial(len(names), np.ones(len(names)) / len(names))
        )
        by = dict(zip(names, counts))
        w = np.asarray([by[g] for g in groups], float)
        y = np.asarray([[float(c in ls) for c in classes] for ls in labels])
        attached = y.any(1)
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 0.05)
        z = np.c_[np.ones(len(x)), (x - mean) / scale]
        ridge = np.eye(z.shape[1]) * regularization
        ridge[0, 0] = 1e-6
        wa = w * np.where(
            attached, max(1, (w * ~attached).sum()) / max(1, (w * attached).sum()), 1
        )
        attachment = np.linalg.solve(
            z.T @ (wa[:, None] * z) + ridge, z.T @ (wa * (2 * attached - 1))
        )
        wp = w * attached
        weight = np.linalg.solve(
            z.T @ (wp[:, None] * z) + ridge, z.T @ (wp[:, None] * y)
        )
        return cls(
            mean, scale, weight, attachment, classes, contextual, regularization, seed
        )

    def predict(self, x):
        z = np.c_[np.ones(len(x)), (x - self.mean) / self.scale]
        attach = z @ self.attach_weight
        scores = z @ self.weight
        return [
            (self.classes[int(v.argmax())], float(a), float(v.max()))
            for a, v in zip(attach, scores)
        ]

    def save(self, path):
        np.savez_compressed(
            path,
            mean=self.mean,
            scale=self.scale,
            weight=self.weight,
            attach_weight=self.attach_weight,
            classes=self.classes,
            contextual=self.contextual,
            regularization=self.regularization,
            seed=self.seed,
        )

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as a:
            return cls(
                **{
                    k: a[k]
                    for k in [
                        "mean",
                        "scale",
                        "weight",
                        "attach_weight",
                        "classes",
                        "contextual",
                        "regularization",
                        "seed",
                    ]
                }
            )
