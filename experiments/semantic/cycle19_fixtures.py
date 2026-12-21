"""Authored local-only clarification and withdrawal controls, fixed before execution."""

import copy
from . import cycle18_fixtures as previous
from .cycle4_corpus import save


def reference_case(variant=False):
    # The reversed 16-name coordination is the documented local-only Lena case.
    case = previous.make_case("sixteen", True)
    # Existing fixture IDs are retained in independent native roots.
    case["name"] = ("variant" if variant else "dev") + "-local-withdrawal"
    if variant:
        # Distinct surrounding candidate inventory; preserve Lena's known slot.
        original_names = previous.NAMES
        previous.NAMES = [*original_names[:2], "Iris", *original_names[3:]]
        case = previous.make_case("sixteen", True)
        previous.NAMES = original_names
        case["name"] = "variant-local-withdrawal"
    clarification = case["messages"][-1]
    withdrawal = copy.deepcopy(clarification)
    withdrawal.update(
        id=case["context"] + "-withdraw-local",
        text="That clarification is withdrawn.",
        timestamp="2026-12-17T00:00:04Z",
        provenance=dict(withdraws_message_id=clarification["id"]),
        expected=copy.deepcopy(case["messages"][1]["expected"]),
        alternatives=copy.deepcopy(case["messages"][1]["alternatives"]),
    )
    case["messages"].append(withdrawal)
    return case


def lock():
    import json
    from pathlib import Path

    old = json.loads(
        Path("docs/semantic-perception/cycle-18-fixture-lock.json").read_text()
    )
    historical = json.loads(
        Path("docs/semantic-perception/cycle-17-fixture-lock.json").read_text()
    )
    value = dict(
        development=old["development"],
        variants=old["variants"],
        historical=historical["development"] + historical["variants"],
        reference_development=[reference_case(), small_case()],
        reference_variants=[reference_case(True), small_case(True)],
        isolation="One fresh native/queue state per independent sequence, both semantic arms; combined-history keeps original order and restarts without resets.",
        independent_annotation=False,
    )
    save("docs/semantic-perception/cycle-19-fixture-lock.json", value)


def small_case(variant=False):
    """Four authored candidate subjects; Lena has a known local-only development path."""
    from .cycle16_fixtures import event

    context = "c19-" + ("variant" if variant else "dev") + "-small-local"
    names = ["Mira", "Lena", "Iris" if variant else "Alice", "Nia"]
    machine, thing = ("motor", "valve") if variant else ("engine", "pump")
    texts = [
        ", ".join(names[:-1]) + " and " + names[-1] + f" inspected the {machine}.",
        f"She repaired the {thing}.",
        'By "she", I meant Lena.',
        "That clarification is withdrawn.",
    ]
    rows = [
        dict(
            id=context + "-" + str(i),
            text=text,
            source="alice",
            context=context,
            timestamp=f"2026-12-21T00:00:0{i}Z",
            provenance={},
            expected=[],
            alternatives=[],
        )
        for i, text in enumerate(texts)
    ]
    rows[3]["provenance"] = dict(withdraws_message_id=rows[2]["id"])
    eligible = [previous.occurrence(rows[0], name) for name in names]
    for i in [1, 2, 3]:
        accepted = i == 2
        rows[i]["expected"] = [
            event(
                rows[1]["id"],
                rows[1]["text"],
                "repaired",
                "repair",
                [
                    (
                        "agent",
                        "She",
                        dict(antecedent=(rows[0]["id"], rows[0]["text"], "Lena"))
                        if accepted
                        else dict(status="UNRESOLVED_REFERENCE"),
                    ),
                    ("patient", thing),
                ],
                resolution="SOURCE_QUALIFIED_INTERPRETATION"
                if accepted
                else "UNRESOLVED",
                context=context,
                source_id="alice",
                source_version=previous.version(rows[1]),
                profile_matches=True,
            )
        ]
        rows[i]["alternatives"] = [
            dict(
                occurrence=previous.occurrence(rows[1], "She"),
                eligible=eligible,
                eligible_order=eligible,
                versions={oid: previous.version(rows[0]) for oid in eligible},
                source_version=previous.version(rows[1]),
                admission_complete=True,
                accepted=previous.occurrence(rows[0], "Lena") if accepted else None,
                conflict=False,
                admission_contract="coordinated-referents-v18",
                scan_complete=True,
                admission_overflow=False,
                eligible_count=4,
                eligible_lower_bound=4,
                excluded_audit_complete=True,
                semantic_coverage="UNESTABLISHED",
                scan_source_versions=sorted(
                    [previous.version(rows[0]), previous.version(rows[1])]
                ),
            )
        ]
    return dict(
        name=("variant" if variant else "dev") + "-small-local",
        context=context,
        messages=rows,
        query=dict(predicates=["predicate:repair"]),
        exposure="AUTHORED_EXPOSED_ENGINEERING",
        independent_annotation=False,
    )


if __name__ == "__main__":
    lock()
