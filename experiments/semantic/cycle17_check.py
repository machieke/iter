"""Whole-answer checks plus authored eligible sets and native dependency versions."""

import copy
from .cycle16_check import check as legacy_check


def check(view, expected, alternatives=None):
    result = legacy_check(view, expected)
    if alternatives is None:
        return result
    failures = list(result["failures"])
    missing = spurious = 0
    unavailable = []
    manifest = view.get("manifest", {}) if view else {}
    records = view.get("records", {}) if view else {}
    if manifest.get("revision_contract") != "contextual-revision-v17":
        failures.append("missing_revision_progress_contract")
        unavailable.append("legacy_revision_progress")
    if manifest.get("pending_revisions") or manifest.get("semantic_complete") is False:
        failures.append("pending_revision_work")
    details = {
        r["value"]["occurrence"]: r["value"]
        for r in records.values()
        if r["kind"] == "contextual_binding"
    }
    for spec in alternatives:
        detail = details.get(spec["occurrence"])
        if not detail:
            failures.append("missing_reference_detail:" + spec["occurrence"])
            continue
        if "eligible" not in detail:
            unavailable.append("legacy_eligibility:" + spec["occurrence"])
            failures.append("missing_eligible_set_metadata")
            continue
        have, want = set(detail["eligible"]), set(spec["eligible"])
        missing += len(want - have)
        spurious += len(have - want)
        if have != want:
            failures.append("eligible_set")
        for field in ["source_version", "admission_complete", "conflict"]:
            if detail.get(field) != spec[field]:
                failures.append(field)
        if detail.get("antecedent") != spec["accepted"]:
            failures.append("accepted_binding")
        if detail.get("antecedent") and detail["antecedent"] not in have:
            failures.append("accepted_rejected_candidate")
        retrieved = {r["occurrence"]: r for r in detail.get("retrieved", [])}
        for oid in have:
            if oid not in records or oid not in retrieved:
                failures.append("undelivered_candidate")
            elif retrieved[oid].get("source_version") != spec["versions"].get(oid):
                failures.append("candidate_dependency_version")
        for path in detail.get("support_paths", []):
            if not path.get("active"):
                failures.append("inactive_justification_path")
            if detail["source_version"] not in path["dependencies"]:
                failures.append("missing_original_dependency")
    result.update(
        correct=not failures,
        failures=failures,
        missing_candidates=missing,
        spurious_candidates=spurious,
        metadata_unavailable=unavailable,
        alternatives_checked=len(alternatives),
    )
    return result


def mutations(view, expected, alternatives):
    """Keep every corrupted receipt; no resolver-derived expected alternatives."""
    cases = []
    for name in [
        "remove_alternative",
        "add_wrong_context",
        "select_rejected",
        "alter_dependency",
        "simultaneous_assignments",
    ]:
        changed = copy.deepcopy(view)
        record = next(
            r for r in changed["records"].values() if r["kind"] == "contextual_binding"
        )
        detail = record["value"]
        if name == "remove_alternative":
            detail["eligible"] = detail["eligible"][1:]
        elif name == "add_wrong_context":
            detail["eligible"].append("wrong-context-occurrence")
        elif name == "select_rejected":
            detail["antecedent"] = "wrong-context-occurrence"
        elif name == "alter_dependency":
            next(
                r for r in detail["retrieved"] if r["occurrence"] in detail["eligible"]
            )["source_version"] = "stale-version"
        else:
            answer = next(
                r["value"] for r in changed["records"].values() if r["kind"] == "answer"
            )
            answer["bindings"].append(answer["bindings"][0])
        outcome = check(changed, expected, alternatives)
        cases.append(dict(name=name, rejected=not outcome["correct"], outcome=outcome))
    return cases
