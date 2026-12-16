"""Six authored lifecycle families, with six sealed wording/order variants."""

from perception.atomspace import identity
from perception.contracts import Message
from perception.registration_lattice import source_version
from .cycle16_fixtures import event


def make_case(family, variant=False):
    tag = ("variant" if variant else "dev") + "-" + family
    context = "c17-" + tag
    names = ["Nia", "Sara"] if variant else ["Mira", "Lena"]
    thing = "valve" if variant else "pump"
    machine = "motor" if variant else "engine"
    intro = (
        f"{names[1]} and {names[0]} inspected the {machine}."
        if variant
        else f"{names[0]} and {names[1]} inspected the {machine}."
    )
    if family == "recovery":
        intro = f'"Zoe inspected the {thing}." ' + intro
    if family == "original-withdrawal":
        names = [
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
        if variant:
            names = list(reversed(names))
        intro = (
            ", ".join(names[:-1]) + " and " + names[-1] + f" inspected the {machine}."
        )
    prefix = f"She repaired the {thing}."
    if family == "mixed-message":
        prefix += f" The {machine} overheated."
    messages = []

    def item(suffix, text, provenance=None, restart=False):
        row = dict(
            id=context + "-" + suffix,
            text=text,
            source="alice",
            context=context,
            timestamp=f"2026-12-16T00:00:{len(messages):02}Z",
            provenance=provenance or {},
            restart=restart,
        )
        messages.append(row)
        return row

    opening = item("i", intro)
    original = item("p", prefix)

    def msg(row):
        return Message(
            row["id"],
            "fixture",
            row["source"],
            row["timestamp"],
            row["text"],
            row["context"],
            row["provenance"],
        )

    def oid(row, word):
        at = row["text"].index(word)
        return identity(
            "occurrence-v12", source_version(msg(row)), [[at, at + len(word)]]
        )

    eligible_names = names[-16:]
    eligibility = dict(
        occurrence=oid(original, "She"),
        eligible=sorted(oid(opening, n) for n in eligible_names),
        versions={
            oid(opening, n): source_version(msg(opening)) for n in eligible_names
        },
        source_version=source_version(msg(original)),
        admission_complete=len(names) <= 16,
        original_message=original["id"],
    )

    def wanted(selected=None, withdrawn=False, conflict=False):
        if withdrawn:
            return [], []
        roles = [
            (
                "agent",
                "She",
                dict(antecedent=(opening["id"], intro, selected))
                if selected
                else dict(status="UNRESOLVED_REFERENCE"),
            ),
            ("patient", thing),
        ]
        answer = event(
            original["id"],
            prefix,
            "repaired",
            "repair",
            roles,
            resolution="SOURCE_QUALIFIED_INTERPRETATION" if selected else "UNRESOLVED",
        )
        answers = [answer]
        if family == "mixed-message":
            answers.append(
                event(
                    original["id"],
                    prefix,
                    "overheated",
                    "overheat",
                    [("participant", machine)],
                )
            )
        for answer in answers:
            answer.update(
                context=context,
                source_id="alice",
                source_version=source_version(msg(original)),
                profile_matches=True,
            )
        return answers, [
            dict(
                eligibility,
                accepted=oid(opening, selected) if selected else None,
                conflict=conflict,
            )
        ]

    def expect(row, selected=None, withdrawn=False, conflict=False):
        row["expected"], row["alternatives"] = wanted(selected, withdrawn, conflict)

    opening.update(expected=[], alternatives=[])
    expect(original)
    selected = eligible_names[-1] if variant else eligible_names[0]
    first = item("c1", f'By "she", I meant {selected}.')
    expect(first, selected if len(names) <= 16 else None)

    def withdraw(suffix, target, selected=None, restart=False):
        row = item(
            suffix,
            "That clarification is withdrawn.",
            dict(withdraws_message_id=target["id"]),
            restart,
        )
        expect(row, selected)
        return row

    if family == "original-withdrawal":
        row = item(
            "w-original",
            "That observation is withdrawn.",
            dict(withdraws_message_id=original["id"]),
        )
        expect(row, withdrawn=True)
        row = withdraw("w-clarification", first)
        expect(row, withdrawn=True)
    elif family == "conflict-replacement":
        other = next(n for n in names if n != selected)
        second = item("c2", f'By "she", I meant {other}.')
        expect(second, conflict=True)
        replacement = item(
            "replace",
            f'By "she", I meant {selected}.',
            dict(withdraws_message_id=second["id"]),
        )
        expect(replacement, selected)
    elif family == "remaining-justification":
        second = item("c2", f'By "she", I meant {selected}.')
        expect(second, selected)
        withdraw("w1", first, selected)
        withdraw("w2", second)
    elif family == "repeat-restart":
        withdraw("w1", first, restart=True)
        second = item("c2", f'By "she", I meant {selected}.')
        expect(second, selected)
        withdraw("w2", second)
    else:
        withdraw("w1", first, restart=family == "recovery")
    return dict(
        name=tag,
        context=context,
        messages=messages,
        query=dict(
            predicates=["predicate:repair"]
            + (["predicate:overheat"] if family == "mixed-message" else [])
        ),
        exposure="SEALED_AUTHORED_VARIANT" if variant else "AUTHORED_DEVELOPMENT",
        independent_annotation=False,
    )


FAMILIES = [
    "recovery",
    "original-withdrawal",
    "conflict-replacement",
    "remaining-justification",
    "mixed-message",
    "repeat-restart",
]


def development():
    return [make_case(f) for f in FAMILIES]


def variants():
    return [make_case(f, True) for f in FAMILIES]
