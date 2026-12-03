"""Finite observation choices bind predictions to exact source occurrences.

Classification is constrained by construction. Validation of free text remains a
separate control and must never be reported as constrained decoding.
"""

import json
import math

from .contracts import digest

SCOPES = dict(
    polarity="UNKNOWN",
    modality="UNKNOWN",
    attribution="UNKNOWN",
    temporal="UNKNOWN",
    correction_target="NONE",
)


def inventory(source_id, text, spans):
    result = []
    for start, end in sorted(set(spans)):
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            raise ValueError("Invalid source occurrence offsets")
        result.append(
            dict(
                id="o:" + digest([source_id, start, end])[:12],
                source_id=source_id,
                start=start,
                end=end,
                text=text[start:end],
                text_hash=digest(text),
            )
        )
    return result


def validate(payload, occurrences, predicates, model_id):
    if isinstance(payload, str):
        payload = json.loads(payload)
    if (
        not isinstance(payload, dict)
        or set(payload) != {"relations"}
        or not isinstance(payload["relations"], list)
    ):
        raise ValueError("Expected an exact finite relation schema")
    lookup = {o["id"]: o for o in occurrences}
    outputs = []
    for r in payload["relations"]:
        if not isinstance(r, dict) or set(r) - {
            "subject",
            "object",
            "predicate",
            *SCOPES,
        }:
            raise ValueError("Unsupported observation fields")
        if (
            r.get("subject") not in lookup
            or r.get("object") not in lookup
            or r["subject"] == r["object"]
        ):
            raise ValueError("Unsupported occurrence reference; no silent repair")
        if r.get("predicate") not in set(predicates) | {
            "NONE",
            "UNRESOLVED",
            "ABSTAIN",
        }:
            raise ValueError("Unsupported predicate")
        scope = {k: r.get(k, v) for k, v in SCOPES.items()}
        # Scope is deliberately unresolved in this benchmark: no independently
        # supervised scope model is available. Model output cannot assert it.
        if scope != SCOPES:
            raise ValueError("Unverified scope cannot become an asserted fact")
        a, b = lookup[r["subject"]], lookup[r["object"]]
        outputs.append(
            dict(
                subject=a["id"],
                object=b["id"],
                predicate=r["predicate"],
                **scope,
                source_id=a["source_id"],
                evidence_span=[min(a["start"], b["start"]), max(a["end"], b["end"])],
                model_id=model_id,
                untrusted_evidence=True,
                asserted_world_fact=False
            )
        )
    return outputs


def classify(occurrences, pairs, predicates, scores, model_id):
    """Argmax is over an enumerated finite set, never over generated references."""
    choices = list(predicates) + ["NONE"]
    if len(scores) != len(pairs):
        raise ValueError("Missing finite candidate score row")
    result = []
    for (a, b), values in zip(pairs, scores):
        if len(values) != len(choices) or any(
            not math.isfinite(float(v)) for v in values
        ):
            raise ValueError("Incomplete/nonfinite finite candidate logits")
        ordered = sorted(range(len(choices)), key=lambda i: (-values[i], choices[i]))
        top = ordered[0]
        maximum = max(values)
        weights = [math.exp(v - maximum) for v in values]
        total = sum(weights)
        relation = validate(
            dict(relations=[dict(subject=a, object=b, predicate=choices[top])]),
            occurrences,
            predicates,
            model_id,
        )[0]
        relation.update(
            confidence=weights[top] / total,
            confidence_provenance="Uncalibrated softmax of finite NLI compatibility logits; not truth",
            alternatives=[
                dict(
                    predicate=choices[i],
                    score=float(values[i]),
                    probability=weights[i] / total,
                )
                for i in ordered
            ],
            constraint="finite-candidate-classification",
            allowed_choices_hash=digest([a, b, choices]),
        )
        result.append(relation)
    return result
