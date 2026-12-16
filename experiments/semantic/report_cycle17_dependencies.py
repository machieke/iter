"""Read-only audits of already delivered authored lifecycle prefixes."""

import json
from .cycle17_common import ROOT, PUBLIC
from .cycle4_corpus import save


def evidence(row, predicate):
    view = row["native"]
    records = view["records"]
    items = []
    for aid in view["manifest"]["answers"]:
        a = records[aid]["value"]
        if a["predicate"] == predicate:
            items.extend(records[e]["value"]["support"] for e in a["evidence"])
    return sorted(items)


def main():
    audits = []
    for attempt in ["development-S-six-final", "acceptance-S-variants"]:
        data = json.loads((ROOT / attempt / "results.json").read_text())["records"]
        tag = "dev" if attempt.startswith("development") else "variant"
        by = {(r["scenario"], r["prefix"]): r for r in data}
        mixed = [by[(tag + "-mixed-message", i)] for i in [1, 2, 3]]
        unaffected = [evidence(r, "predicate:overheat") for r in mixed]
        observed_groups = [
            sorted({s[4] for s in evidence(r, "predicate:repair")}) for r in mixed
        ]
        remaining = [by[(tag + "-remaining-justification", i)] for i in [2, 3, 4, 5]]
        paths = [evidence(r, "predicate:repair") for r in remaining]
        repeat = [by[(tag + "-repeat-restart", i)] for i in [3, 5]]
        reusable = [evidence(r, "predicate:repair") for r in repeat]
        checks = dict(
            unrelated_same_message_support_identical=bool(unaffected[0])
            and all(v == unaffected[0] for v in unaffected),
            original_observation_group_unchanged=bool(observed_groups[0])
            and all(v == observed_groups[0] for v in observed_groups),
            alternative_support_path_counts=[len(v) for v in paths],
            compatible_paths_share_observation_group=len({s[4] for s in paths[1]}) == 1,
            repeated_recovery_reuses_support_identity=reusable[0] == reusable[1],
            worker_restarts=[r["restart"] for r in data if r.get("restart")],
        )
        checks["pass"] = (
            all(
                checks[k]
                for k in [
                    "unrelated_same_message_support_identical",
                    "original_observation_group_unchanged",
                    "compatible_paths_share_observation_group",
                    "repeated_recovery_reuses_support_identity",
                ]
            )
            and checks["alternative_support_path_counts"] == [1, 2, 1, 1]
            and all(r["semantic_equal"] for r in checks["worker_restarts"])
        )
        audits.append(
            dict(
                attempt=attempt,
                checks=checks,
                unaffected_supports=unaffected,
                observation_groups=observed_groups,
                remaining_justifications=paths,
                repeated_recovery=reusable,
            )
        )
    save(
        PUBLIC / "cycle-17-dependency-audit.json",
        dict(
            status="PASS" if all(a["checks"]["pass"] for a in audits) else "FAIL",
            audits=audits,
            scope="Read-only audit of existing authored native/delivered receipts; not new independent observations or natural-language annotation",
        ),
    )
    print([(a["attempt"], a["checks"]) for a in audits])


if __name__ == "__main__":
    main()
