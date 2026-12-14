"""Post-freeze reporting of retained attempts using the locked gate functions.

No model fitting, semantic execution, threshold selection or label changes.
Partitions are selected by the committed recovery contract, never by scores.
"""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .cycle11_evaluate import aggregate
from .cycle14_gates import latency, macro, micro, paired, runtime, semantic
from .cycle4_corpus import save

ROOT = Path(".semantic/cycle-14")
DOCS = Path("docs/semantic-perception")
FROZEN = "99c49f0a036cf2b516ab267a0c027b57882d8ce4"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def public(name, data):
    save(DOCS / ("cycle-14-" + name + ".json"), data)


def record(directory, index, arm):
    return read(ROOT / directory / "records" / f"{index}-{arm.replace('/', '-')}.json")


def roles():
    arms = read(DOCS / "cycle-14-selection.json")["final_role_arms"]
    records = [record("roles-final", i, a) for i in range(40) for a in arms]
    records += [record("roles-final-recovery", i, a) for i in range(14) for a in arms]
    # Original evaluator directory is named roles-final. Preserve its partial tail.
    overlap = []
    for arm in arms:
        p = ROOT / "roles-final/records" / f"40-{arm.replace('/', '-')}.json"
        if not p.exists():
            continue
        old, new = read(p), record("roles-final-recovery", 0, arm)
        keys = set(old) - {"seconds", "new_forwards"}
        assert {k: old[k] for k in keys} == {k: new[k] for k in keys}
        overlap.append(
            dict(
                id=old["id"],
                arm=arm,
                exact=True,
                exclusions=["seconds", "new_forwards"],
            )
        )
    assert len({(r["id"], r["arm"]) for r in records}) == 162
    assert len({r["source"] for r in records}) == 54
    result = dict(
        records=records,
        split="final",
        summary=aggregate(records, "arm", ["trigger", "argument", "role", "grouping"]),
        recovery=dict(
            original_sources=[0, 40],
            resumed_sources=[40, 54],
            overlapping_records=overlap,
        ),
        scope="54 fresh UP source groups; frozen head/role adapter; all sources retained including recovered attempts",
    )
    save(ROOT / "roles-final-merged.json", result)
    public("role-final", result)
    return result


def components():
    arms = ["reference", "role-only", "relation-only"]
    records = [record("components-regression", i, a) for i in range(9) for a in arms]
    for shard in range(1, 4):
        records += [
            record(f"components-regression-shard-{shard}", i, a)
            for i in range(9)
            for a in arms
        ]
    assert len({(r["id"], r["arm"]) for r in records}) == 108
    assert len({r["source"] for r in records}) == 36
    for rows in (
        {a: r for r in records if r["id"] == ident for a in [r["arm"]]}
        for ident in {r["id"] for r in records}
    ):
        for arm in arms[1:]:
            for key in ["selection_ids", "binding_choices", "ordered_pairs"]:
                assert rows[arm][key] == rows["reference"][key], (arm, key)
    result = dict(
        records=records,
        split="regression",
        scope="36 exposed ReDocRED sources; full native integrated pipelines, not fresh confirmation",
    )
    save(ROOT / "components-regression-merged.json", result)
    trimmed = []
    for r in records:
        small = {
            k: v
            for k, v in r.items()
            if k not in {"selection_ids", "binding_choices", "ordered_pairs"}
        }
        small["native_decision_hashes"] = {
            k: hashlib.sha256(json.dumps(r[k], sort_keys=True).encode()).hexdigest()
            for k in ["selection_ids", "binding_choices", "ordered_pairs"]
        }
        trimmed.append(small)
    public(
        "component-metrics",
        dict(
            records=trimmed,
            source_groups=36,
            scope=result["scope"],
            selection_identity_ordered_pairs_exact=True,
        ),
    )
    return result


def native():
    receipts = []
    for name in [
        "native-reference-guard-repair",
        "fresh-native-role-only",
        "fresh-native-relation-only",
    ]:
        d = read(ROOT / name / "results.json")
        atoms = read(ROOT / name / "fault-atoms.json")
        retired = [a for a in atoms if a[0] == "Proposal" and a[2] == "RETIRED_SUPPORT"]
        faults = d["faults"]
        assert retired and faults["pln_before"] and faults["pln_after"]
        assert all(
            x["premises"] > 0 and x["confidence"] > 0 for x in faults["pln_before"]
        )
        assert all(
            x["premises"] == 0 and x["answer"] == "()" and not x["stamps"]
            for x in faults["pln_after"]
        )
        receipts.append(
            dict(
                name=name,
                **{k: v for k, v in d.items() if k not in {"scenarios", "faults"}},
                scenarios=len(d["scenarios"]),
                faults=faults,
                actual_retired_support=retired,
                informative_pln_retraction_verified=True,
                results_sha256=digest(ROOT / name / "results.json"),
                fault_atoms_sha256=digest(ROOT / name / "fault-atoms.json"),
            )
        )
    parity = [
        read(ROOT / ("fresh-parity-" + arm) / "results.json")
        for arm in ["reference", "role-only", "relation-only"]
    ]
    public(
        "runtime-parity",
        dict(
            frozen_revision=FROZEN,
            worker_offline=parity,
            native_integrity=receipts,
            historical_control=read(
                ROOT / "historical-control-timing-repair/results.json"
            ),
            postfreeze_reporting_corrections=[
                "Frozen fault report queried RETIRED_EVIDENCE instead of actual RETIRED_SUPPORT. Supplement counts actual saved native atoms; original report retained.",
                "Frozen PLN assertion used absent direct_evidence key. Supplemental check requires informative before premises/confidence and zero premises/empty answer/stamps after retraction.",
            ],
        ),
    )
    effective = []
    for arm in ["reference", "role-only", "relation-only"]:
        p = ROOT / "frozen-profiles/profiles" / (arm + ".json")
        d = read(p)
        for value in d["artifacts"].values():
            path = Path(value["path"]).resolve()
            value["path"] = str(Path("../..") / path.relative_to(Path.cwd()))
        effective.append(
            dict(
                arm=arm,
                manifest=d,
                receipt=parity[["reference", "role-only", "relation-only"].index(arm)],
            )
        )
    public(
        "effective-profiles",
        dict(
            profiles=effective,
            scope="Executed native profile receipts and portable artifact paths",
        ),
    )


def matrix():
    original = read(ROOT / "runtime-matrix/progress.json")["records"]
    recovered = read(ROOT / "runtime-matrix-recovery/results.json")["records"]
    lock = read(DOCS / "cycle-14-runtime-lock.json")
    records = original + recovered
    assert [r["cell"] for r in records] == lock["order"]
    result = dict(
        records=records,
        scope="One recorded outcome per locked cell after recovery, including failed finite-batch outcomes; original interrupted attempt retained separately, not erased",
    )
    save(ROOT / "runtime-matrix-merged.json", result)
    public("runtime-matrix", result)
    conditional = runtime(ROOT / "runtime-matrix-merged.json")
    for load in ["idle", "loaded"]:
        outcomes = [r["result"] for r in records if r["cell"]["load"] == load]
        conditional[load]["finite_main_completion_gate"] = (
            "PASS"
            if all(
                r.get("main_exit_code") == 0
                and not r.get("errors")
                and r.get("tool_calls") == 10
                for r in outcomes
            )
            else "FAIL"
        )
        conditional[load]["scope_of_frozen_progress_gate"] = (
            "Frozen progress predicate checks native terminal/query state only. The finite-main completion gate additionally requires actual main exit, no batch timeout and all ten planned tool calls."
        )
    interrupted_cell = lock["order"][len(original)]
    interrupted = dict(
        cell=interrupted_cell,
        status="INTERRUPTED_RESOURCE_MONITOR",
        parent_job=read(ROOT / "jobs/runtime-matrix.json"),
        result_directory=".semantic/cycle-14/runtime-matrix/" + interrupted_cell["id"],
        completion_verified=False,
        unexpected_execution_failure=True,
    )
    call_rows, progress, costs, atoms = [], [], [], []
    paths = [
        (r, ROOT / "runtime-matrix" / r["cell"]["id"], "original") for r in original
    ]
    paths += [
        (r, ROOT / "runtime-matrix-recovery" / r["cell"]["id"], "recovery")
        for r in recovered
    ]
    paths += [
        (
            dict(cell=interrupted_cell),
            ROOT / "runtime-matrix" / interrupted_cell["id"],
            "interrupted",
        )
    ]
    for r, path, attempt in paths:
        cell = r["cell"]["id"]
        dynamic = (
            [
                json.loads(x)
                for x in (path / "dynamic-trace.jsonl").read_text().splitlines()
            ]
            if (path / "dynamic-trace.jsonl").exists()
            else []
        )
        if attempt == "interrupted":
            recorded_tools = [
                x for x in dynamic if "/tools/" in x["path"] and x["function"] == "run"
            ]
            log = (path / "main.log").read_text()
            with sqlite3.connect(f"file:{path}/queue.sqlite3?mode=ro", uri=True) as db:
                terminal = db.execute(
                    "select message_id,status,error from jobs"
                ).fetchall()
            interrupted.update(
                recorded_tool_calls=len(recorded_tools),
                observed_tool_latency=latency([x["seconds"] for x in recorded_tools]),
                observed_tool_deadline_misses=sum(
                    x["seconds"] >= 5 for x in recorded_tools
                ),
                unavailable_log_occurrences=log.count("UNAVAILABLE_DEADLINE"),
                transport_errors=log.count("APIConnectionError"),
                remaining_queue_at_inspection=terminal,
                log_sha256=digest(path / "main.log"),
                scope="Worker queue reached done before monitor shutdown, but main then observed service unavailability and transport failure. Full trial completion/quality/restart could not be verified. Main process shutdown tail outlived its original parent and is not fully covered by original registered-root counters.",
            )
        for row in dynamic:
            row["path"] = str(Path(row["path"]).relative_to(path.resolve()))
            call_rows.append(dict(cell=cell, attempt=attempt, **row))
        trace = (
            [json.loads(x) for x in (path / "trace.jsonl").read_text().splitlines()]
            if (path / "trace.jsonl").exists()
            else []
        )
        rpc = [x for x in trace if x["phase"] == "native_rpc"]
        progress.extend(
            dict(cell=cell, attempt=attempt, **x)
            for x in trace
            if x["phase"] != "native_rpc"
        )
        bypid = defaultdict(lambda: [0, 0])
        prepare = defaultdict(lambda: [0, 0])
        for x in trace:
            if x["phase"] == "progress":
                for i, key in enumerate(["forwards", "tokens"]):
                    bypid[x["pid"]][i] = max(bypid[x["pid"]][i], x.get(key, 0))
            if x["phase"] == "operation_prepare":
                for i, key in enumerate(["forwards", "tokens"]):
                    prepare[x["pid"]][i] += x.get(key, 0)
        charged = [
            sum(max(bypid[p][i], prepare[p][i]) for p in set(bypid) | set(prepare))
            for i in range(2)
        ]
        costs.append(
            dict(
                cell=cell,
                attempt=attempt,
                native_rpc_calls=len(rpc),
                native_rpc_errors=sum(not x["ok"] for x in rpc),
                native_rpc_latency=latency([x["seconds"] for x in rpc]),
                forwards_observed=charged[0],
                tokens_observed=charged[1],
                phase_counts=dict(Counter(x["phase"] for x in trace)),
                queue_age=latency(
                    [x["queue_age_seconds"] for x in trace if "queue_age_seconds" in x]
                ),
                trace_sha256=digest(path / "trace.jsonl") if trace else None,
            )
        )
        if (path / "atoms.json").exists():
            count = len(read(path / "atoms.json"))
            assert count < 10000, (cell, count, "requires full uncapped audit")
            atoms.append(
                dict(
                    cell=cell,
                    attempt=attempt,
                    atoms=count,
                    below_default_limit=True,
                    sha256=digest(path / "atoms.json"),
                )
            )
    public(
        "runtime-calls",
        dict(
            records=call_rows,
            scope="Every recorded dynamic call, including import/process startup and interrupted attempt; paths portable",
        ),
    )
    public(
        "runtime-progress", dict(records=progress, costs=costs, snapshot_bounds=atoms)
    )
    public(
        "runtime-attempts",
        dict(
            interrupted=[interrupted],
            complete_original=len(original),
            complete_recovery=len(recovered),
            recorded_matrix=conditional,
            failed_cell_outcomes=[
                r for r in records if r["result"]["status"] != "PASS"
            ],
            all_attempt_progress_gate="FAIL",
            all_attempt_deadline_gate="FAIL_INCOMPLETE_MATRIX",
            scope="Original admitted work was interrupted by monitor; recovery success does not erase this failure. All observed tool deadlines reported separately.",
        ),
    )
    return conditional


def errors(role, comp):
    keys = ["trigger", "argument", "role", "grouping"]
    role_stats = {}
    for arm in sorted({r["arm"] for r in role["records"]}):
        rs = [r for r in role["records"] if r["arm"] == arm]
        role_stats[arm] = dict(
            absolute={k: macro(rs, lambda r, k=k: r[k]["f1"]) for k in keys},
            micro={
                k: micro(
                    rs, lambda r, k=k: [r[k]["tp"], r[k]["predicted"], r[k]["gold"]]
                )
                for k in keys
            },
            gold_arguments=sum(r["gold_arguments"] for r in rs),
            registered_gold_arguments=sum(r["registered_gold_arguments"] for r in rs),
            trigger_misses=sum(len(r["trigger_misses"]) for r in rs),
            attachment_misses=sum(len(r["attachment_misses"]) for r in rs),
            role_errors=sum(len(r["role_errors"]) for r in rs),
            direction_errors=sum(r["direction_errors"] for r in rs),
            unmapped_predictions=sum(r["unmapped_predictions"] for r in rs),
            pending_records=sum(bool(r["pending"]) for r in rs),
            failures=sum(bool(r["failure"]) for r in rs),
        )
    component_stats = {}
    for arm in ["reference", "role-only", "relation-only"]:
        rs = [r for r in comp["records"] if r["arm"] == arm]
        funcs = dict(
            mention_precision=lambda r: r["mention"]["precision"],
            mention_recall=lambda r: r["mention"]["recall"],
            identity_f1=lambda r: r["identity"]["coreference"]["f1"],
            relation_f1=lambda r: r["relation"]["f1"],
            candidate_recall=lambda r: r["candidate_recall"],
        )
        component_stats[arm] = dict(
            absolute={k: macro(rs, f) for k, f in funcs.items()},
            seconds=latency([r["seconds"] for r in rs]),
            pending_records=sum(bool(r["pending"]) for r in rs),
            failures=sum(bool(r["failure"]) for r in rs),
            new_forwards=sum(r["new_forwards"] for r in rs),
        )
    relations = {}
    for name in ["relation-development", "relations-regression"]:
        d = read(ROOT / name / "results.json")
        relations[name] = dict(summary=d["summary"], scope=d["scope"])
    endpoint = read(ROOT / "relation-endpoint-stability-matched-rank/results.json")
    conditional = {}
    for plan in ["global", "gold"]:
        for model in sorted({r["model"] for r in endpoint["records"]}):
            rows = [
                r
                for r in endpoint["records"]
                if r["model"] == model and r["plan"] == plan
            ]
            denominator = sum(r["conditional_positive_pairs"] for r in rows)
            conditional[plan + "/" + model] = dict(
                positive_pairs=denominator,
                top1=sum(r["conditional_top1_correct"] for r in rows)
                / max(1, denominator),
                at_most_two_hit=sum(r["conditional_positive_correct"] for r in rows)
                / max(1, denominator),
            )
    oracle = read(ROOT / "role-oracles-serialization-repair/results.json")
    public("role-oracles", oracle)
    public("native-error-audit", read(ROOT / "native-error-audit.json"))
    public("type-suppression", read(ROOT / "type-suppression.json"))
    public("gold-readback-audit", read(ROOT / "gold-readback-audit.json"))
    public(
        "relation-oracles",
        dict(
            records=read(ROOT / "relations-regression/results.json")["records"],
            endpoint_seed_diagnostics=endpoint,
            scope="Cached native proposal diagnostics, distinct from full integrated execution cost",
        ),
    )
    public(
        "error-analysis",
        dict(
            fresh_role=role_stats,
            integrated_component_regression=component_stats,
            joint_minus_independent={
                k: paired(
                    role["records"],
                    "context-10-0/joint",
                    "context-10-0/independent",
                    lambda r, k=k: r[k]["f1"],
                )
                for k in keys
            },
            relation_oracles=relations,
            relation_conditional_ranking=conditional,
            role_seed_stability=read(ROOT / "role-stability.json"),
            role_oracle_summary=oracle["summary"],
            annotation_scope="UP heads only; frame-specific external ARG labels, no universal agent mapping. ReDocRED positive-only missing labels are not certified negatives. Contextual scope/support/utility remain independently unreviewed.",
        ),
    )


def evidence():
    role = roles()
    comp = components()
    native()
    runtime_result = matrix()
    errors(role, comp)
    gates = semantic(
        ROOT / "roles-final-merged.json",
        ROOT / "components-regression-merged.json",
        read(DOCS / "cycle-14-selection.json"),
    )
    gates.update(
        configuration_parity="PASS",
        native_integrity="PASS",
        annotation_delivery="PASS",
        runtime_recorded_cells=runtime_result,
        runtime_all_attempt_progress="FAIL",
        runtime_all_attempt_deadlines="FAIL_INCOMPLETE_MATRIX",
        runtime_interruption="Original monitor killed idle-restart-1; retained separately. Completed-cell recovery is conditional evidence only.",
        resource_accounting="INCOMPLETE_COUNTER_COVERAGE_AND_MONITOR_INTERRUPTION",
    )
    public("gates", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["roles", "evidence", "native"], required=True
    )
    mode = parser.parse_args().mode
    {"roles": roles, "evidence": evidence, "native": native}[mode]()
