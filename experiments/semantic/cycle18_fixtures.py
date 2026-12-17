"""Authored inventories from source spans; no parser/resolver-generated gold."""

from perception.atomspace import identity
from perception.contracts import Message
from perception.registration_lattice import source_version
from .cycle16_fixtures import event

NAMES = [
    "Mira",
    "Lena",
    "Alice",
    "Nia",
    "Sara",
    "Emma",
    "Olivia",
    "Sophia",
    "Ava",
    "Mia",
    "Isabella",
    "Amelia",
    "Evelyn",
    "Abigail",
    "Emily",
    "Ella",
    "Zoe",
]
FAMILIES = ["nested", "sixteen", "seventeen", "distractors", "provenance", "inventory"]


def message(row):
    return Message(
        row["id"],
        "fixture",
        row["source"],
        row["timestamp"],
        row["text"],
        row["context"],
        row["provenance"],
    )


def version(row):
    return source_version(message(row))


def occurrence(row, word):
    at = row["text"].index(word)
    return identity("occurrence-v12", version(row), [[at, at + len(word)]])


def make_case(family, variant=False):
    name = ("variant" if variant else "dev") + "-" + family
    context = "c18-" + name
    names = list(reversed(NAMES)) if variant else list(NAMES)
    machine, thing = ("motor", "valve") if variant else ("engine", "pump")
    rows = []

    def item(
        suffix,
        text,
        *,
        second=None,
        source="alice",
        other_context=None,
        provenance=None,
    ):
        row = dict(
            id=context + "-" + suffix,
            text=text,
            source=source,
            context=other_context or context,
            timestamp=f"2026-12-17T00:00:{len(rows) if second is None else second:02}Z",
            provenance=provenance or {},
            expected=[],
            alternatives=[],
        )
        rows.append(row)
        return row

    def listing(words):
        return (
            ", ".join(words[:-1]) + " and " + words[-1] + f" inspected the {machine}."
        )

    if family == "inventory":
        omitted = item("omitted", f"{names[0]} inspected the {machine}.", second=0)
        opening = item("retained", listing(names[1:]), second=1)
        eligible = [(omitted, names[0])] + [(opening, n) for n in names[1:]]
    else:
        selected_names = (
            names[:4]
            if family == "nested"
            else names[:16]
            if family == "sixteen"
            else names
            if family == "seventeen"
            else names[:2]
        )
        if family == "provenance":
            item(
                "other-author",
                f"{selected_names[0]} inspected the {machine}.",
                source="bob",
            )
            item(
                "other-context",
                f"{selected_names[0]} inspected the {machine}.",
                other_context=context + "-other",
            )
        intro = listing(selected_names)
        if family == "distractors":
            distractors = names[-3:]
            intro = (
                f"The {machine} inspected {distractors[0]}, {distractors[1]} and {distractors[2]}. "
                f'"{names[-4]} inspected the {thing}." '
                + listing(selected_names)[:-1]
                + f" that impressed {distractors[0]}."
            )
        opening = item("intro", intro)
        eligible = [(opening, n) for n in selected_names]
    original = item(
        "original",
        f"She repaired the {thing}.",
        second=3 if family == "inventory" else None,
    )

    def expect(row, inventory, accepted=None):
        retained = inventory[-16:]
        roles = [
            (
                "agent",
                "She",
                dict(antecedent=(accepted[0]["id"], accepted[0]["text"], accepted[1]))
                if accepted
                else dict(status="UNRESOLVED_REFERENCE"),
            ),
            ("patient", thing),
        ]
        answer = event(
            original["id"],
            original["text"],
            "repaired",
            "repair",
            roles,
            resolution="SOURCE_QUALIFIED_INTERPRETATION" if accepted else "UNRESOLVED",
            context=context,
            source_id="alice",
            source_version=version(original),
            profile_matches=True,
        )
        ordered = [occurrence(r, n) for r, n in retained]
        row.update(
            expected=[answer],
            alternatives=[
                dict(
                    occurrence=occurrence(original, "She"),
                    eligible=ordered,
                    eligible_order=ordered,
                    versions={occurrence(r, n): version(r) for r, n in retained},
                    source_version=version(original),
                    admission_complete=len(inventory) <= 16,
                    accepted=occurrence(*accepted) if accepted else None,
                    conflict=False,
                    admission_contract="coordinated-referents-v18",
                    scan_complete=True,
                    admission_overflow=len(inventory) > 16,
                    eligible_count=len(inventory),
                    eligible_lower_bound=len(inventory),
                    excluded_audit_complete=True,
                    semantic_coverage="UNESTABLISHED",
                    scan_source_versions=sorted(
                        {version(original)} | {version(r) for r, _ in inventory}
                    ),
                )
            ],
        )

    expect(original, eligible)
    if family == "inventory":
        withdrawn = item(
            "withdraw-omitted",
            "That earlier observation is withdrawn.",
            second=4,
            provenance=dict(withdraws_message_id=omitted["id"]),
        )
        remaining = eligible[1:]
        expect(withdrawn, remaining)
        late = item("late-earlier", f"{names[0]} inspected the {machine}.", second=0)
        expect(late, [(late, names[0])] + remaining)
        last = item(
            "withdraw-late",
            "That earlier observation is withdrawn.",
            second=5,
            provenance=dict(withdraws_message_id=late["id"]),
        )
        expect(last, remaining)
    else:
        chosen = eligible[-1] if variant else eligible[0]
        clarification = item("clarification", f'By "she", I meant {chosen[1]}.')
        expect(clarification, eligible, chosen if len(eligible) <= 16 else None)
        if family == "provenance":
            withdrawal = item(
                "withdraw-clarification",
                "That clarification is withdrawn.",
                provenance=dict(withdraws_message_id=clarification["id"]),
            )
            expect(withdrawal, eligible)
    assert len(rows) <= 6
    return dict(
        name=name,
        context=context,
        messages=rows,
        query=dict(predicates=["predicate:repair"]),
        exposure="PRELOCKED_AUTHORED_VARIANT" if variant else "AUTHORED_DEVELOPMENT",
        independent_annotation=False,
    )


def development():
    return [make_case(f) for f in FAMILIES]


def variants():
    return [make_case(f, True) for f in FAMILIES]


def ordered_expectations(cases):
    """Add provenance order to older fixed sets without using parser output."""
    import re

    for case in cases:
        if not any(row.get("alternatives") for row in case["messages"]):
            continue
        order = {}
        for index, row in enumerate(case["messages"]):
            for match in re.finditer(r"\w+", row["text"]):
                oid = identity(
                    "occurrence-v12", version(row), [[match.start(), match.end()]]
                )
                order[oid] = (
                    row["timestamp"],
                    index,
                    row["id"],
                    match.start(),
                    match.end(),
                )
        for row in case["messages"]:
            for spec in row.get("alternatives") or []:
                if "eligible_order" not in spec:
                    spec["eligible_order"] = sorted(
                        spec["eligible"], key=lambda oid: order[oid]
                    )
    return cases
