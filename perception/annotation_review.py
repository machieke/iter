"""Blinded contextual annotation exchange and read-only native evaluation.

This module validates provenance; it cannot establish a reviewer's independence.
Raw packets and reviewer identities belong in the private artifact directory.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

SECTIONS = (
    "occurrences",
    "identities",
    "events",
    "relations",
    "corrections",
    "queries",
)
SUPPORT = {"supported", "unsupported", "unresolved"}


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blank_labels():
    return {k: [] for k in SECTIONS}


def validate(row, reviewed=False):
    required = {
        "schema_version",
        "id",
        "source_group",
        "source",
        "license",
        "split",
        "version",
        "prefix",
        "turns",
        "masks",
        "labels",
        "reviews",
        "adjudication",
    }
    if set(row) != required or row["schema_version"] != 1:
        raise ValueError("Invalid annotation envelope or unknown keys")
    if (
        row["split"] not in {"train", "calibration", "development", "final"}
        or row["version"] != 1
    ):
        raise ValueError("Invalid split/version")
    if not row["source_group"] or not row["license"] or not row["source"]:
        raise ValueError("Source/license provenance required")
    turns = row["turns"]
    if (
        not turns
        or row["prefix"] != len(turns)
        or len({t["id"] for t in turns}) != len(turns)
    ):
        raise ValueError("Prefix must contain exactly the visible distinct turns")
    for i, t in enumerate(turns):
        if set(t) != {"id", "speaker", "text", "text_hash", "index"} or t["index"] != i:
            raise ValueError("Invalid chronological turn")
        if t["text_hash"] != text_hash(t["text"]):
            raise ValueError("Text version/hash mismatch")
    if set(row["masks"]) != set(SECTIONS) or any(
        type(v) is not bool for v in row["masks"].values()
    ):
        raise ValueError("Explicit partial masks required")
    labels = row["labels"]
    if set(labels) != set(SECTIONS) or any(
        not isinstance(v, list) for v in labels.values()
    ):
        raise ValueError("Invalid label sections")
    tids = {t["id"]: t for t in turns}

    def span(s):
        if s["turn"] not in tids:
            raise ValueError("Evidence outside visible prefix")
        text = tids[s["turn"]]["text"]
        a, b = s["start"], s["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError("Impossible Unicode code-point span")
        if "text" in s and s["text"] != text[a:b]:
            raise ValueError("Span roundtrip failed")
        return text[a:b]

    nodes = set()
    for section in SECTIONS:
        for item in labels[section]:
            if not isinstance(item, dict) or not item.get("id") or item["id"] in nodes:
                raise ValueError("Duplicate/missing label identity")
            nodes.add(item["id"])
    occurrences = {v["id"] for v in labels["occurrences"]}
    for o in labels["occurrences"]:
        span(o)
        if o["kind"] not in {
            "entity",
            "concept",
            "event",
            "argument",
            "quantity",
            "time",
            "other",
            "unresolved",
        }:
            raise ValueError("Unknown occurrence kind")
    for i in labels["identities"]:
        if (
            not {i["left"], i["right"]} <= occurrences
            or i["relation"] not in {"same", "nonlink", "unresolved"}
            or i["level"] not in {"instance", "concept"}
        ):
            raise ValueError("Dangling/invalid identity label")
    for e in labels["events"]:
        if not isinstance(e.get("predicate"), str) or not e["predicate"]:
            raise ValueError("Event predicate/frame label required; UNKNOWN permitted")
        if e["trigger"] not in occurrences or any(
            a["occurrence"] not in occurrences or not a["role"] for a in e["arguments"]
        ):
            raise ValueError("Dangling trigger/argument")
        validate_scope(e["scope"])
        if "alternatives" not in e:
            raise ValueError("Explicit event alternatives required")
    for r in labels["relations"]:
        if not {r["subject"], r["object"]} <= nodes or r["support"] not in SUPPORT:
            raise ValueError("Dangling endpoint or invalid support")
        if not isinstance(r["predicates"], list) or not r["predicates"]:
            raise ValueError("Predicate/UNKNOWN alternatives required")
        validate_scope(r["scope"])
        for evidence in r["evidence"]:
            span(evidence)
        if r["support"] == "supported" and not r["evidence"]:
            raise ValueError("Supported interpretation requires visible evidence")
    for c in labels["corrections"]:
        if (
            c["turn"] not in tids
            or not set(c["affected"]) <= nodes
            or c["authorized"] not in {True, False, "unresolved"}
        ):
            raise ValueError("Invalid correction dependency")
    for q in labels["queries"]:
        if (
            q["prefix"] != row["prefix"]
            or not isinstance(q["pattern"], list)
            or not isinstance(q["acceptable_answers"], list)
        ):
            raise ValueError("Query answer must use this visible prefix")
        if q["status"] not in SUPPORT or "evidence" not in q:
            raise ValueError("Query evidence/status required")
        for evidence in q["evidence"]:
            span(evidence)
    reviews = row["reviews"]
    for review in reviews:
        if not all(
            review.get(k)
            for k in ["reviewer_id", "timestamp", "method", "independence_declaration"]
        ):
            raise ValueError("Reviewer provenance omitted")
        if (
            review["method"] != "human_blind_first_pass"
            or review.get("saw_model_predictions") is not False
        ):
            raise ValueError("Independent first pass must be blinded human review")
        if not isinstance(review.get("labels"), dict) or set(review["labels"]) != set(
            SECTIONS
        ):
            raise ValueError("Preserve each review's complete label sections")
        validate(dict(row, labels=review["labels"], reviews=[], adjudication=None))
    if reviewed:
        minimum = 2 if row["split"] == "final" else 1
        if len({r["reviewer_id"] for r in reviews}) < minimum:
            raise ValueError("Insufficient independent reviewer provenance")
        disagree = len({json.dumps(r["labels"], sort_keys=True) for r in reviews}) > 1
        adjudication = row["adjudication"]
        if disagree and not (
            adjudication
            and adjudication.get("reviewer_id")
            and adjudication.get("rationale")
            and adjudication.get("preserved_alternatives") is not None
        ):
            raise ValueError(
                "Disagreement requires explicit ambiguity-preserving adjudication"
            )
        if not disagree and labels != reviews[0]["labels"]:
            raise ValueError("Imported labels differ from unanimous review")
    return row


def validate_scope(scope):
    if set(scope) != {"attribution", "polarity", "modality", "time"} or any(
        v is None or v == "" for v in scope.values()
    ):
        raise ValueError(
            "Scope requires attribution, polarity, modality and time (UNKNOWN permitted)"
        )


def validate_collection(rows, reviewed=False):
    ids, groups, texts = set(), {}, {}
    for row in rows:
        validate(row, reviewed)
        if row["id"] in ids:
            raise ValueError("Duplicate packet ID")
        ids.add(row["id"])
        group, split = row["source_group"], row["split"]
        if group in groups and groups[group] != split:
            raise ValueError("Source group split overlap")
        groups[group] = split
        context_hash = text_hash("\n".join(t["text"] for t in row["turns"]))
        old = texts.setdefault(context_hash, split)
        if old != split:
            raise ValueError("Exact visible-context split overlap")
    return rows


def blind_prefix(row, prefix):
    if not 1 <= prefix <= len(row["turns"]):
        raise ValueError("Prefix outside source chronology")
    view = copy.deepcopy(row)
    view.update(
        prefix=prefix,
        turns=view["turns"][:prefix],
        labels=blank_labels(),
        reviews=[],
        adjudication=None,
        masks={k: False for k in SECTIONS},
    )
    view["id"] = row["id"].split("@prefix-")[0] + "@prefix-" + str(prefix)
    return validate(view)


def evaluate_native(space, row, reviewed=True, turn_messages=None, projections=None):
    """Evaluate reviewed native query expectations at this exact online prefix.

    Review queries carry structural native patterns and acceptable sets of bindings;
    unknown/unreviewed queries never count as negatives. No source text is executed.
    """
    validate(row, reviewed=reviewed)
    if reviewed and turn_messages is None:
        raise ValueError(
            "Reviewed query evaluation requires an exact native prefix mapping"
        )
    if turn_messages is not None:
        validate_native_prefix(space, row, turn_messages)
    if not row["masks"]["queries"]:
        return dict(status="UNREVIEWED", eligible=0, correct=0, records=[])
    from .atomspace import canonical

    records = []
    for q in row["labels"]["queries"]:
        projection = (projections or {}).get(q["id"])
        if projection and projection.get("contract") == "native-answers-v15":
            if turn_messages is None:
                raise ValueError("Structured queries require exact prefix mapping")
            records.append(
                dict(
                    id=q["id"],
                    scored=True,
                    **evaluate_structured_projection(
                        space,
                        row,
                        turn_messages,
                        projection,
                        supported=q["status"] == "supported",
                    ),
                )
            )
            continue
        if q["status"] == "unresolved":
            records.append(dict(id=q["id"], status="UNRESOLVED", scored=False))
            continue
        if q["status"] == "supported":
            records.append(
                dict(
                    id=q["id"],
                    scored=True,
                    correct=False,
                    status="PROJECTION_LOSS",
                    projection_loss="Supported query needs structured active-evidence/scope projection",
                )
            )
            continue
        actual = space.query(q["pattern"], q.get("template"), 4096)

        def key(answers):
            return sorted(canonical(a) for a in answers)

        records.append(
            dict(
                id=q["id"],
                actual=actual,
                correct=any(
                    key(actual) == key(option) for option in q["acceptable_answers"]
                ),
                scored=True,
                evidence=q["evidence"],
            )
        )
    return dict(
        status="EVALUATED",
        eligible=sum(r["scored"] for r in records),
        correct=sum(r.get("correct", False) for r in records),
        records=records,
    )


def validate_native_prefix(space, row, turn_messages):
    if set(turn_messages) != {t["id"] for t in row["turns"]}:
        raise ValueError("Native turn mapping must equal the visible prefix")
    messages = space.atoms("Message")
    if {a[1] for a in messages} != set(turn_messages.values()):
        raise ValueError(
            "Native evaluation space contains missing/future/other messages"
        )
    for turn in row["turns"]:
        message = next(a for a in messages if a[1] == turn_messages[turn["id"]])
        if message[5] != turn["text"]:
            raise ValueError("Native message text/version mismatch")


def evaluate_graph(space, row, turn_messages, reviewed=True, projections=None):
    """Native structural readback with explicit projection loss and partial masks.

    Occurrences compile directly from reviewed code-point spans. For richer labels,
    reviewers supply a `native_expectation` (pattern, optional template and sets of
    acceptable answers). This accommodates schema-specific roles, scope, qualified
    support and explicit ambiguity without a hidden ARG0/Agent or identity mapping.
    Missing projections count as losses, never successful or silently excluded gold.
    The caller must provide an isolated AtomSpace containing exactly this prefix.
    """
    validate(row, reviewed=reviewed)
    from .atomspace import canonical, variable as V

    validate_native_prefix(space, row, turn_messages)
    records = []
    for section in SECTIONS[:-1]:
        if not row["masks"][section]:
            continue
        for item in row["labels"][section]:
            unresolved = (
                item.get("support") == "unresolved"
                or item.get("relation") == "unresolved"
                or item.get("kind") == "unresolved"
                or item.get("authorized") == "unresolved"
            )
            if unresolved and not (
                item.get("native_expectation") or (projections or {}).get(item["id"])
            ):
                records.append(
                    dict(
                        id=item["id"],
                        section=section,
                        scored=False,
                        status="UNRESOLVED",
                    )
                )
                continue
            expectation = (projections or {}).get(
                item["id"], item.get("native_expectation")
            )
            if expectation is None and section == "occurrences":
                actual = space.query(
                    [
                        "Occurrence",
                        V("o"),
                        turn_messages[item["turn"]],
                        [[item["start"], item["end"]]],
                        V("text"),
                        V("kind"),
                    ],
                    V("o"),
                    4096,
                )
                records.append(
                    dict(
                        id=item["id"],
                        section=section,
                        scored=True,
                        correct=bool(actual),
                        status="SPAN_ONLY",
                        actual=actual,
                        projection_loss="Occurrence type needs an explicit native expectation",
                    )
                )
                continue
            if expectation is None:
                records.append(
                    dict(
                        id=item["id"],
                        section=section,
                        scored=True,
                        correct=False,
                        status="PROJECTION_LOSS",
                        projection_loss="Missing explicit native expectation",
                    )
                )
                continue
            if expectation.get("contract") == "native-answers-v15":
                result = evaluate_structured_projection(
                    space,
                    row,
                    turn_messages,
                    expectation,
                    supported=item.get("support") == "supported",
                )
                records.append(
                    dict(id=item["id"], section=section, scored=True, **result)
                )
                continue
            if item.get("support") == "supported":
                records.append(
                    dict(
                        id=item["id"],
                        section=section,
                        scored=True,
                        correct=False,
                        status="PROJECTION_LOSS",
                        projection_loss="Supported relationships require native-answers-v15 active evidence and complete scope projection",
                    )
                )
                continue
            if not isinstance(expectation.get("pattern"), list) or not isinstance(
                expectation.get("acceptable_answers"), list
            ):
                raise ValueError("Invalid native graph expectation")
            actual = space.query(
                expectation["pattern"], expectation.get("template"), 4096
            )

            def key(answers):
                return sorted(canonical(a) for a in answers)

            records.append(
                dict(
                    id=item["id"],
                    section=section,
                    scored=True,
                    status="EVALUATED",
                    correct=any(
                        key(actual) == key(v) for v in expectation["acceptable_answers"]
                    ),
                    actual=actual,
                    evidence=item.get("evidence", []),
                )
            )
    return dict(
        status="EVALUATED" if any(row["masks"].values()) else "UNREVIEWED",
        eligible=sum(r["scored"] for r in records),
        correct=sum(
            r.get("correct", False) and not r.get("projection_loss") for r in records
        ),
        projection_losses=sum(bool(r.get("projection_loss")) for r in records),
        records=records,
        queries=evaluate_native(space, row, reviewed, turn_messages, projections),
    )


def evaluate_structured_projection(
    space, row, turn_messages, expectation, supported=False
):
    """Separate post-review adapter; blind labels and partial masks are immutable."""
    from .native_answers import answers
    from .atomspace import canonical

    validate_native_prefix(space, row, turn_messages)
    fields = expectation.get("required_fields", [])
    required = {
        "event",
        "predicate",
        "bindings",
        "attribution",
        "polarity",
        "modality",
        "time",
        "active_evidence",
        "resolution",
    }
    if (
        not isinstance(fields, list)
        or not fields
        or (supported and not required <= set(fields))
    ):
        return dict(
            correct=False,
            status="PROJECTION_LOSS",
            projection_loss="Required structured fields or supported scope/evidence omitted",
        )
    messages = space.atoms("Message")
    contexts = {m[2] for m in messages if m[1] in set(turn_messages.values())}
    values = [a for context in contexts for a in answers(space, context)["answers"]]
    select = expectation.get("select", {})
    values = [a for a in values if all(a.get(k) == v for k, v in select.items())]
    loss = any(
        any(k not in a for k in fields) or (supported and not a["active_evidence"])
        for a in values
    )
    actual = [{k: a.get(k, "UNSUPPORTED_FIELD") for k in fields} for a in values]
    acceptable = expectation.get("acceptable_answers", [])
    valid = all(
        isinstance(option, list)
        and all(isinstance(a, dict) and set(a) == set(fields) for a in option)
        for option in acceptable
    )
    correct = bool(
        valid
        and acceptable
        and not loss
        and any(
            sorted(map(canonical, actual)) == sorted(map(canonical, v))
            for v in acceptable
        )
    )
    return dict(
        correct=correct,
        status="EVALUATED",
        actual=actual,
        contract="native-answers-v15",
        **({"projection_loss": "Unsupported required field"} if loss else {}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet")
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--output")
    args = p.parse_args()
    rows = [
        json.loads(line)
        for line in Path(args.packet).read_text().splitlines()
        if line.strip()
    ]
    validate_collection(rows, args.reviewed)
    if args.output:
        target = Path(args.output)
        if target.exists():
            raise FileExistsError("Immutable import destination exists")
        target.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        target.chmod(0o600)
    print(
        json.dumps(
            dict(
                records=len(rows),
                reviewed=args.reviewed,
                final_double_review_required=True,
            )
        )
    )


def exchange_schema():
    """Machine-readable field contract; cross-reference checks remain in validate."""
    string = {"type": "string", "minLength": 1}

    def array(item):
        return {"type": "array", "items": item}

    def obj(properties, required=None, extra=True):
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": extra,
        }

    span = obj(
        dict(
            turn=string,
            start={"type": "integer", "minimum": 0},
            end={"type": "integer", "minimum": 1},
            text={"type": "string"},
        ),
        ["turn", "start", "end"],
    )
    scope = obj(
        {k: string for k in ["attribution", "polarity", "modality", "time"]},
        extra=False,
    )
    expectation = obj(
        dict(
            pattern={"type": "array"},
            template={},
            acceptable_answers=array({"type": "array"}),
        ),
        ["pattern", "acceptable_answers"],
    )
    occurrence = obj(
        dict(
            id=string,
            **span["properties"],
            kind={
                "enum": [
                    "entity",
                    "concept",
                    "event",
                    "argument",
                    "quantity",
                    "time",
                    "other",
                    "unresolved",
                ]
            },
            native_expectation=expectation,
        ),
        ["id", "turn", "start", "end", "kind"],
    )
    identity = obj(
        dict(
            id=string,
            left=string,
            right=string,
            relation={"enum": ["same", "nonlink", "unresolved"]},
            level={"enum": ["instance", "concept"]},
            native_expectation=expectation,
        ),
        ["id", "left", "right", "relation", "level"],
    )
    event = obj(
        dict(
            id=string,
            trigger=string,
            predicate=string,
            roleset=string,
            arguments=array(obj(dict(occurrence=string, role=string))),
            scope=scope,
            alternatives={"type": "array"},
            native_expectation=expectation,
        ),
        ["id", "trigger", "predicate", "arguments", "scope", "alternatives"],
    )
    relation = obj(
        dict(
            id=string,
            subject=string,
            object=string,
            predicates=array(string),
            support={"enum": sorted(SUPPORT)},
            scope=scope,
            evidence=array(span),
            native_expectation=expectation,
        ),
        ["id", "subject", "object", "predicates", "support", "scope", "evidence"],
    )
    correction = obj(
        dict(
            id=string,
            turn=string,
            affected=array(string),
            authorized={"enum": [True, False, "unresolved"]},
            native_expectation=expectation,
        ),
        ["id", "turn", "affected", "authorized"],
    )
    query = obj(
        dict(
            id=string,
            prefix={"type": "integer", "minimum": 1},
            **expectation["properties"],
            status={"enum": sorted(SUPPORT)},
            evidence=array(span),
        ),
        ["id", "prefix", "pattern", "acceptable_answers", "status", "evidence"],
    )
    labels = obj(
        {
            k: array(v)
            for k, v in zip(
                SECTIONS, [occurrence, identity, event, relation, correction, query]
            )
        },
        extra=False,
    )
    review = obj(
        dict(
            reviewer_id=string,
            timestamp=string,
            method={"const": "human_blind_first_pass"},
            independence_declaration=string,
            saw_model_predictions={"const": False},
            labels=labels,
        )
    )
    properties = dict(
        schema_version={"const": 1},
        id=string,
        source_group=string,
        source=string,
        license=string,
        split={"enum": ["train", "calibration", "development", "final"]},
        version={"const": 1},
        prefix={"type": "integer", "minimum": 1},
        turns=array(
            obj(
                dict(
                    id=string,
                    speaker=string,
                    text={"type": "string"},
                    text_hash={"type": "string", "pattern": "^[0-9a-f]{64}$"},
                    index={"type": "integer", "minimum": 0},
                ),
                extra=False,
            )
        ),
        masks=obj({k: {"type": "boolean"} for k in SECTIONS}, extra=False),
        labels=labels,
        reviews=array(review),
        adjudication={"type": ["object", "null"]},
    )
    return dict(
        obj(properties, extra=False),
        title="Cycle14 contextual review exchange",
        **{"$schema": "https://json-schema.org/draft/2020-12/schema"},
        semantic_validation="Use perception.annotation_review.validate_collection for spans, prefix, references, immutable versions, source splits and review/adjudication provenance.",
    )


if __name__ == "__main__":
    main()
