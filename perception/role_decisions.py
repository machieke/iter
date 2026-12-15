"""Version 15 matched head admission, native-width features and bounded roles."""

import itertools
import json
import math
import time
import numpy as np
from .atomspace import identity
from .role_evidence import RoleScorer, features as compressed_features
from .registration_lattice import ENTITY

CONTRACT = "role-decisions-v15:head32:same-sentence:output8:top2:exact4096:beam8"


def pack_hypothesis(record):
    """Lossless native string chunks below the existing 65536-character limit."""
    from .atomspace import canonical

    encoded = canonical(record)
    return [
        "JSON_ROLE_ASSIGNMENTS_V15_1",
        [encoded[i : i + 32000] for i in range(0, len(encoded), 32000)],
    ]


def unpack_hypothesis(value):
    if isinstance(value, str):
        return json.loads(value)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or value[0] != "JSON_ROLE_ASSIGNMENTS_V15_1"
    ):
        raise ValueError("Unknown native role hypothesis encoding")
    return json.loads("".join(value[1]))


def candidates(doc, registered, trigger, policy="registered"):
    if policy not in {"entity", "registered"}:
        raise ValueError("Unknown admission policy")
    heads = {
        r["head"]
        for r in registered
        if r.get("head") is not None
        and (policy == "registered" or set(r["kinds"]) & ENTITY)
    }
    sentence = doc[trigger].sent
    return sorted(
        (h for h in heads if h != trigger and sentence.start <= h < sentence.end),
        key=lambda h: (abs(h - trigger), h),
    )[:32]


def features(doc, pairs, token_vectors, width="compressed"):
    if width == "compressed":
        return compressed_features(doc, pairs, token_vectors, True)
    if width != "full":
        raise ValueError("Unknown feature width")
    vectors = np.asarray(token_vectors, dtype=np.float64)
    if vectors.shape != (len(doc), 1024):
        raise ValueError("Full-width input must retain all 1024 pinned coordinates")
    syntax = compressed_features(doc, pairs, None, False)
    result = np.empty((len(pairs), 4156), dtype=np.float64)
    result[:, :60] = syntax
    for row, (trigger, head) in zip(result, pairs):
        lo, hi = sorted([trigger, head])
        row[60:] = np.r_[
            vectors[trigger],
            vectors[head],
            vectors[lo : hi + 1].mean(0),
            vectors[trigger] * vectors[head],
        ]
    return result


class RoleReadout(RoleScorer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.mean) not in {188, 4156}:
            raise ValueError("Invalid Cycle15 readout width")
        self.width = "full" if len(self.mean) == 4156 else "compressed"
        self.contract = identity(CONTRACT, self.width, self.contract)

    def alternatives(self, x):
        z = np.c_[np.ones(len(x)), (x - self.mean) / self.scale]
        attaches, labels = z @ self.attach_weight, z @ self.weight
        result = []
        for attach, scores in zip(attaches, labels):
            top = sorted(
                range(len(scores)), key=lambda k: (-scores[k], self.classes[k])
            )[:2]
            choices = [
                dict(state="UNATTACHED", roles=[], score=0.0),
                dict(state="UNRESOLVED", roles=[], score=0.0),
            ]
            choices.extend(
                dict(
                    state="ATTACHED",
                    roles=[self.classes[k]],
                    score=float(attach + 0.25 * (scores[k] - 0.5)),
                )
                for k in top
            )
            if len(top) == 2 and all(scores[k] > 0.5 for k in top):
                choices.append(
                    dict(
                        state="ATTACHED",
                        roles=sorted(self.classes[k] for k in top),
                        score=float(attach + 0.25 * (sum(scores[k] for k in top) - 1)),
                    )
                )
            result.append(
                dict(
                    attachment=float(attach),
                    labels=[[self.classes[k], float(scores[k])] for k in top],
                    choices=choices,
                )
            )
        return result


def assign(doc, trigger, heads, evidence, method="independent", output_cap=8):
    """All admitted heads enter both methods; output bound is only final/structural.

    Joint factors are defeasible parser evidence: coordinated heads favor matching
    roles and a directly attached subject/object pair favors ARG0/ARG1 together.
    Neither factor enforces one participant per role or forbids shared arguments.
    """
    started = time.monotonic()
    if len(heads) > 32 or len(heads) != len(evidence) or output_cap != 8:
        raise ValueError("Unmatched assignment budget")
    options = [e["choices"] for e in evidence]
    factor_evaluations = 0

    def pair(i, a, j, b):
        nonlocal factor_evaluations
        if not a["roles"] or not b["roles"]:
            return 0.0
        x, y = doc[heads[i]], doc[heads[j]]
        value = 0.0
        if (x.dep_ == "conj" and x.head.i == y.i) or (
            y.dep_ == "conj" and y.head.i == x.i
        ):
            value += 0.1 if set(a["roles"]) & set(b["roles"]) else -0.1
        if x.head.i == trigger and y.head.i == trigger:
            if (
                x.dep_ == "nsubj"
                and y.dep_ in {"dobj", "obj"}
                and "ARG0" in a["roles"]
                and "ARG1" in b["roles"]
            ):
                value += 0.1
            if (
                y.dep_ == "nsubj"
                and x.dep_ in {"dobj", "obj"}
                and "ARG0" in b["roles"]
                and "ARG1" in a["roles"]
            ):
                value += 0.1
        factor_evaluations += int(value != 0)
        return value

    def objective(chosen):
        return sum(c["score"] for c in chosen) + sum(
            pair(i, a, j, b)
            for i, a in enumerate(chosen)
            for j, b in enumerate(chosen)
            if i < j
        )

    space = math.prod(map(len, options))
    expansions = 0
    if method == "independent":
        best = [max(group, key=lambda x: x["score"]) for group in options]
        attached = sorted(
            (i for i, c in enumerate(best) if c["roles"]),
            key=lambda i: (-best[i]["score"], heads[i]),
        )
        for i in attached[output_cap:]:
            best[i] = options[i][0]
        alternatives = [best]
        expansions = sum(map(len, options))
        solver = "independent"
    elif method in {"joint", "beam-diagnostic"}:
        if space <= 4096 and method == "joint":
            values = []
            for chosen in itertools.product(*options):
                expansions += 1
                if sum(bool(c["roles"]) for c in chosen) <= output_cap:
                    values.append((objective(chosen), list(chosen)))
            ranked = sorted(values, key=lambda x: -x[0])[:8]
            solver = "exact"
        else:
            ranked = [(0.0, [])]
            for i, group in enumerate(options):
                extended = []
                for score, chosen in ranked:
                    for option in group:
                        expansions += 1
                        if (
                            sum(bool(c["roles"]) for c in chosen)
                            + bool(option["roles"])
                            > output_cap
                        ):
                            continue
                        extended.append(
                            (
                                score
                                + option["score"]
                                + sum(
                                    pair(i, option, j, c) for j, c in enumerate(chosen)
                                ),
                                chosen + [option],
                            )
                        )
                ranked = sorted(extended, key=lambda x: -x[0])[:8]
            solver = "beam"
        alternatives = [chosen for _, chosen in ranked]
        best = alternatives[0] if alternatives else []
    else:
        raise ValueError("Unknown role assignment")
    receipt = dict(
        contract=CONTRACT,
        solver=solver,
        admitted_heads=len(heads),
        output_heads=sum(bool(c["roles"]) for c in best),
        possible_assignments=space,
        expansions=expansions,
        truncated=solver == "beam",
        beam_width=8,
        nonneutral_factor_evaluations=factor_evaluations,
        objective=objective(best),
        approximation_gap=0.0 if solver == "exact" else None,
        seconds=time.monotonic() - started,
    )
    return best, alternatives, receipt
