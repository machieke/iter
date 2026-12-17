"""Frozen numerical reporting: failed attempts remain visible in denominators."""

import json
from pathlib import Path
from statistics import mean
from collections import Counter
from .cycle18_common import ROOT, PUBLIC
from .cycle18_accept import schedule
from .cycle16_check import check as event_check
from .cycle14_runtime import semantic
from .cycle4_corpus import save
from .cycle8_corpus import sha


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def terminal(path):
    if not path.exists():
        return None
    rows = [
        json.loads(json.loads(line)["content"])
        for line in path.read_text().splitlines()
        if line
    ]
    return next(
        (r for r in reversed(rows) if r.get("cycle16_final") or r.get("final")), None
    )


def mains():
    cells = []
    for cell in schedule():
        name = cell["name"]
        result = read(ROOT / name / "results.json", {})
        validity = read(ROOT / f"{name}-validity.json", {})
        final = terminal(ROOT / name / "responses.jsonl")
        valid = validity.get("valid") is True
        complete = bool(
            valid
            and result.get("status") == "PASS"
            and (result.get("native_check") or {}).get("correct")
            and (result.get("delivered_check") or {}).get("correct")
            and result.get("delivery_fidelity")
            and final
            and final.get("status") == "CURRENT_COMPLETE"
        )
        cells.append(
            dict(
                cell,
                attempted=validity.get("attempted", False),
                valid=valid,
                receipt_available=bool(result),
                native_check_available=result.get("native_check") is not None,
                native_correct=(result.get("native_check") or {}).get("correct"),
                delivered_check_available=result.get("delivered_check") is not None,
                delivered_correct=(result.get("delivered_check") or {}).get("correct"),
                fidelity=result.get("delivery_fidelity"),
                clean_exit=result.get("main_exit_code") == 0 if result else None,
                core_actions=result.get("core_calls"),
                tool_calls=result.get("tool_calls"),
                max_helper_seconds=result.get("max_tool_seconds"),
                final_status=final.get("status") if final else "NOT_DELIVERED",
                final_delivered=final is not None,
                complete_within_bounds=complete,
                charged_seconds=result.get("charged_completion_seconds"),
                penalized_seconds=(
                    result["charged_completion_seconds"] if complete else 240
                )
                if valid
                else None,
                errors=result.get("errors", []),
                consumer_errors=result.get("consumer_errors", []),
                correction_in_flight=result.get("correction_in_flight"),
                stale_cursor_seen=result.get("stale_cursor_seen"),
                restart=result.get("restart"),
                prefix_checks=result.get("prefix_checks"),
                source_sha256=sha(ROOT / name / "results.json") if result else None,
            )
        )
    pairs = []
    for pair in range(6):
        old, new = [
            next(c for c in cells if c.get("pair") == pair and c["arm"] == arm)
            for arm in ["R17", "R18"]
        ]
        valid = old["valid"] and new["valid"]
        both = old["complete_within_bounds"] and new["complete_within_bounds"]
        pairs.append(
            dict(
                pair=pair,
                scenario=old["scenario"],
                valid=valid,
                R17=old["penalized_seconds"],
                R18=new["penalized_seconds"],
                successful_pair_ratio=new["charged_seconds"] / old["charged_seconds"]
                if both
                else None,
                both_complete=both,
            )
        )
    valid_pairs = sum(p["valid"] for p in pairs)
    means = {
        arm: mean(c["penalized_seconds"] for c in cells if c["arm"] == arm)
        if valid_pairs == 6
        else None
        for arm in ["R17", "R18"]
    }
    scenarios = {
        s: {
            a: mean(p[a] for p in pairs if p["scenario"] == s)
            if all(p["valid"] for p in pairs if p["scenario"] == s)
            else None
            for a in ["R17", "R18"]
        }
        for s in ["ordinary", "correction"]
    }
    nonregression = (
        valid_pairs == 6
        and means["R18"] <= means["R17"]
        and all(v["R18"] <= v["R17"] for v in scenarios.values())
    )
    return dict(
        cells=cells,
        pairs=pairs,
        valid_pairs=valid_pairs,
        mean_penalized_seconds=means,
        scenario_means=scenarios,
        cost_nonregression=nonregression,
        successes={
            a: sum(c["complete_within_bounds"] for c in cells if c["arm"] == a)
            for a in ["R17", "R18", "S18"]
        },
        denominators=dict(R17=6, R18=6, S18=2),
        failure_penalty_seconds=240,
        invalid_or_unexecuted_cost=None,
        scope="Fixed controlled pairs; successful ratios describe their subset only. No population speed/reliability claim.",
    )


def worker(path):
    data = read(path / "results.json", {})
    rows = data.get("records", [])
    summaries = []
    for row in rows:
        view = row["native"]
        details = {
            r["value"]["occurrence"]: r["value"]
            for r in view["records"].values()
            if r["kind"] == "contextual_binding"
        }
        inventories = []
        for expected in row.get("alternatives") or []:
            actual = details.get(expected["occurrence"], {})
            want, have = expected["eligible"], actual.get("eligible", [])
            retrieved = {
                r["occurrence"]: r.get("source_version")
                for r in actual.get("retrieved", [])
            }
            inventories.append(
                dict(
                    occurrence=expected["occurrence"],
                    expected_inventory=want,
                    actual_inventory=have,
                    expected_order=expected.get("eligible_order"),
                    expected_versions=expected["versions"],
                    actual_versions=retrieved,
                    exclusions=[
                        r
                        for r in actual.get("retrieved", [])
                        if r.get("reason") != "ELIGIBLE"
                    ],
                    exclusion_count=actual.get("exclusion_count"),
                    eligible_lower_bound=actual.get("eligible_lower_bound"),
                    scan_source_versions=actual.get("scan_source_versions"),
                    exact_set=set(want) == set(have),
                    order=(have == expected["eligible_order"])
                    if "eligible_order" in expected
                    else None,
                    missing=sorted(set(want) - set(have)),
                    out_of_set=sorted(set(have) - set(want)),
                    versions_match=all(
                        retrieved.get(o) == expected["versions"].get(o) for o in have
                    ),
                    accepted_match=actual.get("antecedent") == expected["accepted"],
                    accepted=actual.get("antecedent"),
                    expected_accepted=expected["accepted"],
                    conflict_match=actual.get("conflict") == expected["conflict"],
                    conflict=actual.get("conflict"),
                    expected_conflict=expected["conflict"],
                    admission_complete=actual.get("admission_complete"),
                    expected_complete=expected["admission_complete"],
                    eligible_count=actual.get("eligible_count"),
                    admission_overflow=actual.get("admission_overflow"),
                    scan_complete=actual.get("scan_complete"),
                    excluded_audit_complete=actual.get("excluded_audit_complete"),
                    semantic_coverage=actual.get("semantic_coverage"),
                )
            )
        summaries.append(
            dict(
                case=row["case"],
                event_correct=event_check(view, row["expected"])["correct"],
                full_contract=row["native_check"]["correct"],
                fidelity=row["delivery_fidelity"],
                delivered_correct=(row.get("delivered_check") or {}).get("correct"),
                failure=row.get("failure"),
                inventories=inventories,
                failures=row["native_check"]["failures"],
                metadata_unavailable=row["native_check"].get(
                    "metadata_unavailable", []
                ),
                pages=len(row["pages"]),
                max_page_seconds=max(
                    (p["seconds"] for p in row["pages"]), default=None
                ),
            )
        )
    inventories = [i for r in summaries for i in r["inventories"]]
    return dict(
        profile_id=data.get("profile", {}).get("id"),
        checkpoints=len(rows),
        scenarios=len({r["scenario"] for r in rows}),
        event_correct=sum(r["event_correct"] for r in summaries),
        full_contract=sum(r["full_contract"] for r in summaries),
        delivered_fidelity=sum(r["fidelity"] for r in summaries),
        inventory_checkpoints=len(inventories),
        metadata_unavailable_checkpoints=sum(
            bool(r["metadata_unavailable"]) for r in summaries
        ),
        exact_inventories=sum(i["exact_set"] for i in inventories),
        missing_candidates=sum(len(i["missing"]) for i in inventories),
        out_of_set_candidates=sum(len(i["out_of_set"]) for i in inventories),
        failures=[
            r
            for r in summaries
            if not r["full_contract"] or not r["fidelity"] or r["failure"]
        ],
        records=summaries,
        source_sha256=sha(path / "results.json") if data else None,
    )


def components(path):
    data = read(path / "results.json", {})
    records = data.get("records", [])
    pairs = {}
    for row in records:
        pairs.setdefault(row["id"], {})[row["arm"]] = row
    changes = []
    for identifier, arms in pairs.items():
        if set(arms) != {"S17", "S18"}:
            changes.append(dict(id=identifier, failure="missing paired arm"))
            continue
        a, b = arms["S17"], arms["S18"]
        different = [
            k
            for k in [
                "native_predictions",
                "controls",
                "registered",
                "failure",
                "pending",
            ]
            if a[k] != b[k]
        ]
        if different or a["failure"] or b["failure"] or a["pending"] or b["pending"]:
            changes.append(
                dict(
                    id=identifier,
                    fields=different,
                    before={k: a[k] for k in different},
                    after={k: b[k] for k in different},
                    failures=[a["failure"], b["failure"]],
                    pending=[a["pending"], b["pending"]],
                )
            )
    return dict(
        sources=len(pairs),
        records=len(records),
        changes=changes,
        exact_unchanged_sources=len(pairs) - len(changes),
        summary=data.get("summary"),
        source_sha256=sha(path / "results.json") if data else None,
    )


def parity():
    before = ROOT / "acceptance-legacy-R17"
    after = ROOT / "acceptance-legacy-R18"
    a, b = read(before / "results.json", {}), read(after / "results.json", {})
    ar, br = (
        {r["case"]: r for r in a.get("records", [])},
        {r["case"]: r for r in b.get("records", [])},
    )
    differences = [
        k
        for k in sorted(set(ar) | set(br))
        if k not in ar or k not in br or ar[k]["native"] != br[k]["native"]
    ]
    aa, bb = read(before / "atoms.json"), read(after / "atoms.json")
    atom_equal = (
        semantic(aa) == semantic(bb) if aa is not None and bb is not None else None
    )
    main_pairs = []
    for pair in range(6):
        folders = [ROOT / f"acceptance-pair-{pair}-{arm}" for arm in ["R17", "R18"]]
        results = [read(p / "results.json", {}) for p in folders]
        comparable = all(
            r.get("delivery_fidelity")
            and (r.get("native_check") or {}).get("correct")
            and (r.get("delivered_check") or {}).get("correct")
            for r in results
        )
        views = [read(p / "consumer-current.json") for p in folders]
        main_pairs.append(
            dict(
                pair=pair,
                comparable=comparable,
                exact_native_delivered_view_equal=(views[0] == views[1])
                if comparable
                else None,
            )
        )
    return dict(
        comparable=len(set(ar) & set(br)),
        expected=47,
        view_differences=differences,
        semantic_atoms_equal=atom_equal,
        main_pairs=main_pairs,
        exclusions=["Delta transaction hashes", "OPERATION_COST operational timing"],
    )


def trace_cost(path):
    methods = Counter()
    evaluations = Counter()
    rpc_seconds = evaluation_seconds = wait_seconds = 0.0
    probes = malformed = 0
    for name in ["trace.jsonl", "native-trace.jsonl"]:
        source = path / name
        if not source.exists():
            continue
        with source.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if row.get("phase") == "native_rpc":
                    methods[row["method"]] += 1
                    rpc_seconds += row.get("seconds", 0)
                elif row.get("phase") == "native_evaluation":
                    evaluations[row["operation"]] += 1
                    evaluation_seconds += row.get("execute_receive_decode_seconds", 0)
                elif row.get("phase") in {"readiness_wait", "readiness_wait_v18"}:
                    wait_seconds += row.get("wait_seconds", row.get("seconds", 0))
                    probes += row.get("probes", row.get("polls", 0))
    return dict(
        rpcs=dict(methods),
        native_evaluations=dict(evaluations),
        cumulative_rpc_seconds=rpc_seconds,
        cumulative_native_evaluation_seconds=evaluation_seconds,
        cumulative_readiness_wait_seconds=wait_seconds,
        readiness_probes=probes,
        malformed_trace_lines=malformed,
        interpretation="Nested/overlapping spans are descriptive; do not add them to charged completion time.",
    )


def main():
    save(PUBLIC / "cycle-18-main-results.json", mains())
    workers = {
        p.name: worker(p)
        for p in sorted(ROOT.iterdir())
        if p.is_dir()
        and (p / "results.json").exists()
        and isinstance(read(p / "results.json"), dict)
        and "records" in read(p / "results.json", {})
        and read(p / "results.json", {}).get("records")
        and "native_check" in read(p / "results.json", {})["records"][0]
    }
    save(PUBLIC / "cycle-18-worker-results.json", workers)
    save(
        PUBLIC / "cycle-18-components.json",
        {
            p.name: components(p)
            for p in sorted(ROOT.glob("*components*"))
            if (p / "results.json").exists()
        },
    )
    save(PUBLIC / "cycle-18-runtime-parity.json", parity())
    validation = {
        p.name: read(p / "results.json")
        for p in sorted(ROOT.iterdir())
        if p.is_dir()
        and (
            p.name.startswith("diagnostic-")
            or p.name.startswith("verification-")
            or p.name.startswith("review-import-")
        )
        and (p / "results.json").exists()
    }
    for receipt in sorted((ROOT / "jobs").glob("diagnostic-*.json")):
        if receipt.name.endswith(".lease.json") or receipt.stem in validation:
            continue
        job = read(receipt)
        checkpoints = read(ROOT / receipt.stem / "checkpoints.json", [])
        validation[receipt.stem] = dict(
            status=job.get("status"),
            results_available=False,
            job_receipt_sha256=sha(receipt),
            log=str(receipt.with_suffix(".log")),
            retained_checkpoints=[
                dict(input=r["input"], check=r["check"]) for r in checkpoints
            ],
        )
    save(PUBLIC / "cycle-18-validation.json", validation)
    jobs = {
        p.stem: read(p)
        for p in sorted((ROOT / "jobs").glob("*.json"))
        if not p.name.endswith(".lease.json")
    }
    save(
        PUBLIC / "cycle-18-costs.json",
        dict(
            jobs=jobs,
            fits=0,
            paid_usd=0,
            max_sampled_rss_bytes=max(
                (j.get("peak_sampled_rss_bytes", 0) for j in jobs.values()), default=0
            ),
            max_sampling_gap_seconds=max(
                (j.get("max_sample_gap_seconds", 0) for j in jobs.values()), default=0
            ),
            interpretation="Supervised experiment process accounting; editing/reporting excluded. All original attempts retained.",
            trace_costs={
                c["name"]: trace_cost(ROOT / c["name"])
                for c in schedule()
                if (ROOT / c["name"]).exists()
            },
            readiness_diagnostic_cost=trace_cost(ROOT / "diagnostic-2-protocol"),
        ),
    )


if __name__ == "__main__":
    main()
