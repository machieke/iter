"""Join fixed worker cases without erasing failed attempts or duplicate exposure."""

from .cycle18_common import ROOT, PUBLIC
from .cycle18_report import read, worker
from .cycle4_corpus import save


def rows(name, limit=None):
    result = worker(ROOT / name)
    return result["records"][:limit] if limit else result["records"]


def compare(before, after, expected):
    a = {r["case"]: r for r in before}
    b = {r["case"]: r for r in after}
    comparisons = []
    for name in sorted(set(a) | set(b)):
        left, right = a.get(name), b.get(name)
        comparisons.append(
            dict(
                case=name,
                available=left is not None and right is not None,
                S17=left,
                S18=right,
            )
        )
    summaries = {}
    for arm, records in [("S17", before), ("S18", after)]:
        inventories = [i for r in records for i in r["inventories"]]
        summaries[arm] = dict(
            checkpoints=len(records),
            inventory_checkpoints=len(inventories),
            exact_inventory=sum(i["exact_set"] for i in inventories),
            missing_candidates=sum(len(i["missing"]) for i in inventories),
            out_of_set_candidates=sum(len(i["out_of_set"]) for i in inventories),
            event_correct=sum(r["event_correct"] for r in records),
            faithful=sum(r["fidelity"] for r in records),
            full_new_contract=sum(r["full_contract"] for r in records),
            new_metadata_unavailable=sum(
                bool(r["metadata_unavailable"]) for r in records
            ),
        )
    return dict(
        expected_prefixes=expected,
        paired_available=len(set(a) & set(b)),
        summaries=summaries,
        cases=comparisons,
        interpretation="Both arms use final R18 production transport/controller and fixed expected source spans. S17 lacks newly versioned completeness fields; that alone is not a candidate-quality regression. Report sets, versions, accepted bindings, events and fidelity separately.",
    )


def main():
    value = {
        "development": compare(
            rows("acceptance-development-S17"), rows("development-new-S18-repair"), 24
        ),
        "new_authored_variants": compare(
            rows("acceptance-new-S17"), rows("acceptance-new-S18"), 24
        ),
        "historical_exposed": compare(
            rows("acceptance-exposed-development-S17")
            + rows("acceptance-exposed-variants-S17"),
            rows("development-exposed-S18", 30)
            + rows("development-exposed-variants-S18"),
            60,
        ),
        "retained_failed_exposed_attempt": read(
            ROOT / "jobs/development-exposed-S18.json"
        ),
        "exposure": "Initial combined S18 attempt completed 37/60 and then failed. Its first 30 form the original development cohort. The separate 30-prefix variant cohort repeats 7 observed prefixes and supplies the remaining 23; never count these as 67 distinct checkpoints or erase the original failure.",
    }
    save(PUBLIC / "cycle-18-candidate-comparisons.json", value)


if __name__ == "__main__":
    main()
