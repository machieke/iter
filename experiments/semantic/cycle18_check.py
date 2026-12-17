"""Exact whole-event, ordered inventory and versioned completeness checks."""

import copy
from .cycle17_check import check as previous, mutations as previous_mutations

FIELDS = [
    "admission_contract",
    "scan_complete",
    "admission_overflow",
    "eligible_count",
    "eligible_lower_bound",
    "excluded_audit_complete",
    "semantic_coverage",
    "scan_source_versions",
]


def check(view, expected, alternatives=None):
    result = previous(view, expected, alternatives)
    details = {
        r["value"]["occurrence"]: r["value"]
        for r in (view or {}).get("records", {}).values()
        if r["kind"] == "contextual_binding"
    }
    failures = list(result["failures"])
    unavailable = list(result.get("metadata_unavailable", []))
    for detail in details.values():
        if detail.get("admission_contract") == "coordinated-referents-v18":
            for field, value in dict(
                admission_revision=2,
                source_scan_bound=256,
                ancestry_bound=32,
                conjunction_child_bound=32,
                extraction_policy="registered-single-token-compatible-subject/conj-comma-list-v18-r2",
                semantic_coverage="UNESTABLISHED",
            ).items():
                if detail.get(field) != value:
                    failures.append("admission_policy:" + field)
    for spec in alternatives or []:
        detail = details.get(spec["occurrence"], {})
        if (
            "eligible_order" in spec
            and detail.get("eligible") != spec["eligible_order"]
        ):
            failures.append("eligible_order")
        for field in FIELDS:
            if field not in spec:
                continue
            if field not in detail:
                unavailable.append(field)
            if detail.get(field) != spec[field]:
                failures.append(field)
        if spec.get("admission_contract"):
            if not set(spec["scan_source_versions"]).issubset(
                detail.get("dependencies", [])
            ):
                failures.append("missing_inventory_dependency")
            if detail.get("admission_complete") and (
                not detail.get("scan_complete") or detail.get("admission_overflow")
            ):
                failures.append("false_complete_inventory")
            if detail.get("antecedent") and not detail.get("admission_complete"):
                failures.append("accepted_incomplete_inventory")
    result.update(
        correct=not failures, failures=failures, metadata_unavailable=unavailable
    )
    return result


def mutations(view, expected, alternatives):
    cases = previous_mutations(view, expected, alternatives)
    for name in [
        "false_scan_completion",
        "false_overflow",
        "reordered_inventory",
        "stale_scan_version",
    ]:
        changed = copy.deepcopy(view)
        detail = next(
            r["value"]
            for r in changed["records"].values()
            if r["kind"] == "contextual_binding"
        )
        if name == "false_scan_completion":
            detail["scan_complete"] = not detail["scan_complete"]
        elif name == "false_overflow":
            detail["admission_overflow"] = not detail["admission_overflow"]
        elif name == "reordered_inventory":
            detail["eligible"] = list(reversed(detail["eligible"]))
        else:
            detail["scan_source_versions"] = ["stale-source-version"]
        outcome = check(changed, expected, alternatives)
        cases.append(dict(name=name, rejected=not outcome["correct"], outcome=outcome))
    return cases
