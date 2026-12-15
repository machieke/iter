"""Whole-scope exact authored checker; no favorable-duplicate escape hatch."""

from collections import Counter

from perception.atomspace import canonical


def semantic_answers(view):
    records = view["records"]
    result = []
    for aid in view["manifest"]["answers"]:
        a = records[aid]["value"]
        source = records[a["source"]]["value"]
        versions = source["versions"]
        bindings = []
        for bid in a["bindings"]:
            b = records[bid]["value"]
            references = [records[r]["value"] for r in b["references"]]
            exact = [
                r
                for r in references
                if r["binding"] in {"ROLE_HEAD_ONLY", "ORACLE_HEAD"}
            ]
            observed = sorted(
                {
                    (o["message"], tuple(tuple(s) for s in o["components"]))
                    for r in exact or references
                    for o in [records[r["occurrence"]]["value"]]
                }
            )
            antecedents = []
            for did in b["contextual_details"]:
                detail = records[did]["value"]
                if detail["antecedent"]:
                    o = records[detail["antecedent"]]["value"]
                    antecedents.append([o["message"], o["components"]])
            bindings.append(
                dict(
                    role=b["role"],
                    position=b["position"],
                    observed=[[m, [list(s) for s in spans]] for m, spans in observed],
                    antecedents=antecedents,
                    status=b["status"],
                )
            )
        result.append(
            dict(
                event=a["event"],
                context=view["manifest"]["scope"]["context"],
                source_id=source["source"],
                source_version=versions[0][0]
                if len(versions) == 1
                else "MISSING_OR_AMBIGUOUS",
                profile_matches=bool(versions)
                and all(v[1] == view["manifest"]["profile"] for v in versions),
                message=a["message"],
                predicate=a["predicate"],
                bindings=bindings,
                **{
                    k: a[k]
                    for k in (
                        "polarity",
                        "modality",
                        "attribution",
                        "quotation",
                        "time",
                        "resolution",
                        "schema_status",
                    )
                },
                evidence_active=bool(a["evidence"])
                and all(
                    records[e]["value"]["active"]
                    and records[e]["value"]["support"][1:4]
                    == [e, a["assertion"], a["message"]]
                    for e in a["evidence"]
                ),
                current=a["current"],
            )
        )
    return sorted(result, key=canonical)


def check(view, expected):
    try:
        actual = semantic_answers(view)
    except (KeyError, TypeError, ValueError) as error:
        return dict(correct=False, failures=["missing_required_detail:" + str(error)])
    failures = []
    if Counter(a["event"] for a in actual) != Counter(a["event"] for a in expected):
        failures.append("complete_event_multiset")
    for spec in expected:
        found = [a for a in actual if a["event"] == spec["event"]]
        if len(found) != 1:
            failures.append("missing_or_conflicting_event:" + str(spec["event"]))
            continue
        a = found[0]
        for field, value in spec.items():
            if field == "bindings":
                want = Counter(canonical(b) for b in value)
                have = Counter(canonical(b) for b in a[field])
                if have != want:
                    failures.append("participant_collection:" + str(spec["event"]))
            elif a.get(field) != value:
                failures.append(field + ":" + str(spec["event"]))
        if not a["evidence_active"] or not a["current"]:
            failures.append("stale_or_missing_active_evidence")
        if not a["profile_matches"]:
            failures.append("source_profile_mismatch")
    return dict(
        correct=not failures,
        failures=failures,
        expected=len(expected),
        actual=len(actual),
    )
