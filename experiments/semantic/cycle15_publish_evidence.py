"""Publish numeric Cycle15 evidence; raw corpus text and native journals stay private."""

import json
import hashlib
from pathlib import Path
from collections import defaultdict
from experiments.semantic.cycle15_common import paired
from experiments.semantic.cycle11_evaluate import aggregate

ROOT = Path(".semantic/cycle-15")
PUBLIC = Path("docs/semantic-perception")


def read(name):
    return json.loads((ROOT / name).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def redact(value):
    if isinstance(value, dict):
        return {
            k: hashlib.sha256(str(v).encode()).hexdigest()
            if k == "source"
            else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def write(name, value):
    value = dict(value, data_notice="cycle-15-data-notice.md")
    (PUBLIC / ("cycle-15-" + name + ".json")).write_text(
        json.dumps(redact(value), indent=2) + "\n"
    )


def components():
    controls = read("development-audit-v15-gold/controls.json")
    independent = read("development-independent-v151/results.json")
    joint = read("development-joint-v151/results.json")
    records = controls["records"] + independent["records"] + joint["records"]
    keys = [
        "id",
        "source",
        "arm",
        "profile_id",
        "trigger",
        "argument",
        "role",
        "grouping",
        "seconds",
        "failure",
        "pending",
        "new_forwards",
        "native",
        "registered",
    ]
    primary = [{k: r[k] for k in keys if k in r} for r in records]
    comparisons = {}
    pairs = [
        ("context-10-0/independent", "admission-only"),
        ("compressed-1-0/independent", "full-100-0/independent"),
        ("compressed-1-0/independent", "compressed-1-0/joint"),
        ("full-100-0/independent", "full-100-0/joint"),
    ]
    for baseline, treatment in pairs:
        comparisons[baseline + " -> " + treatment] = {
            k: paired(records, baseline, treatment, k)
            for k in ["argument", "role", "grouping"]
        }
    write(
        "role-comparisons",
        dict(
            records=primary,
            summary=aggregate(
                records, "arm", ["trigger", "argument", "role", "grouping"]
            ),
            comparisons=comparisons,
            scope="Development selection and mechanism evidence; not untouched confirmation",
            source_artifacts={
                str(ROOT / p): sha(ROOT / p)
                for p in [
                    "development-independent-v151/results.json",
                    "development-joint-v151/results.json",
                ]
            },
        ),
    )
    write("conditional-width-oracles", read("conditional-width-oracles/results.json"))
    write("mechanisms-development", read("development-mechanisms/results.json"))
    write("gold-readback-development", read("development-audit-v15-gold/gold.json"))
    write("legacy-corrected-controls", controls)
    write(
        "argument-loss-ledger-development",
        read("development-audit-v15-gold/ledger.json"),
    )
    if (ROOT / "regression-audit/gold.json").exists():
        controls = read("regression-audit/controls.json")
        current = read("roles-regression15/results.json")
        records = controls["records"] + [
            {**r, "arm": "selected-rerun"} for r in current["records"]
        ]
        write(
            "role-regression",
            dict(
                records=[{k: r[k] for k in keys if k in r} for r in records],
                summary=aggregate(
                    records, "arm", ["trigger", "argument", "role", "grouping"]
                ),
                statistics={
                    base: {
                        k: paired(records, base, "selected-rerun", k)
                        for k in ["argument", "role", "grouping"]
                    }
                    for base in ["reference", "context-10-0/independent"]
                },
                scope="54 previously exposed Cycle14 final sources; selected profile frozen before access; selected/comparator identity is not a gain",
            ),
        )
        write("gold-readback-regression", read("regression-audit/gold.json"))
        write("argument-loss-ledger-regression", read("regression-audit/ledger.json"))
    if (ROOT / "regression-mechanisms-recovery/results.json").exists():
        write(
            "mechanisms-regression", read("regression-mechanisms-recovery/results.json")
        )


def relations():
    result = {}
    for split, path in [
        ("development", "relation-development-recovery"),
        ("regression", "relation-regression"),
    ]:
        value = read(path + "/results.json")
        value["statistics"] = {
            f"top{k}": paired(
                value["records"],
                f"reference/top{k}/automatic",
                f"evidence/top{k}/automatic",
                "relation",
            )
            for k in [1, 2]
        }
        result[split] = value
    write("relation-comparisons", result)
    if (ROOT / "relation-cache-reconciliation/results.json").exists():
        write(
            "relation-cache-reconciliation",
            read("relation-cache-reconciliation/results.json"),
        )


def runtime():
    file = ROOT / "runtime/attempts.json"
    if not file.exists():
        return
    attempts = json.loads(file.read_text())
    write("runtime-attempts", attempts)
    breakdown = []
    checkpoints = []
    for trial in attempts["attempts"]:
        root = ROOT / "runtime" / trial["cell"]
        trace = (
            [
                json.loads(line)
                for line in (root / "trace.jsonl").read_text().splitlines()
            ]
            if (root / "trace.jsonl").exists()
            else []
        )
        phases = defaultdict(list)
        for r in trace:
            if "seconds" in r:
                phases[r["phase"]].append(r["seconds"])
        prepare = defaultdict(list)
        for r in trace:
            if r["phase"] == "operation_prepare":
                prepare[r.get("operation", "UNKNOWN")].append(r.get("seconds", 0))
        stamps = trial["result"].get("stamps", {})
        row = dict(
            cell=trial["cell"],
            stamps=stamps,
            phase_counters={
                k: dict(count=len(v), sum_seconds=sum(v), maximum_seconds=max(v))
                for k, v in phases.items()
            },
            operation_preparation={
                k: dict(count=len(v), seconds=sum(v)) for k, v in prepare.items()
            },
            trace_sha256=sha(root / "trace.jsonl") if trace else None,
            accounting="Phase sums overlap (preparation includes RPC/encoding); do not add them. Warmup wait is end minus durable admission, including work and harness polling. Complete total retains startup/warmup/main. Cleanup tail is separately charged wall time.",
        )
        if "warmup_completed" in stamps:
            row["warmup_wait_seconds"] = (
                stamps["warmup_completed"] - stamps["warmup_durable_admission"]
            )
            warm = [r for r in trace if r.get("job_id") == "warmup"]
            row["warmup_native_rpc"] = dict(
                count=sum(r["phase"] == "native_rpc" for r in warm),
                seconds=sum(
                    r.get("seconds", 0) for r in warm if r["phase"] == "native_rpc"
                ),
            )
            row["warmup_neural"] = dict(
                forwards=sum(
                    r.get("forwards", 0)
                    for r in warm
                    if r["phase"] == "operation_prepare"
                ),
                tokens=sum(
                    r.get("tokens", 0)
                    for r in warm
                    if r["phase"] == "operation_prepare"
                ),
            )
            row["warmup_progress_seconds"] = sum(
                r.get("seconds", 0) for r in warm if r["phase"] == "progress"
            )
            row["warmup_wait_outside_progress_seconds"] = (
                row["warmup_wait_seconds"] - row["warmup_progress_seconds"]
            )
            grouped = defaultdict(list)
            for r in warm:
                if r["phase"] == "operation_prepare":
                    grouped[r.get("operation", "UNKNOWN")].append(r.get("seconds", 0))
            row["warmup_operations"] = {
                k: dict(count=len(v), seconds=sum(v)) for k, v in grouped.items()
            }
        dynamic = root / "dynamic-trace.jsonl"
        if dynamic.exists():
            groups = defaultdict(list)
            for line in dynamic.read_text().splitlines():
                r = json.loads(line)
                groups[r["function"]].append(r)
            row["main_dynamic_calls"] = {
                k: dict(
                    count=len(v),
                    seconds=sum(r.get("seconds", 0) for r in v),
                    import_startup_seconds=sum(
                        r.get("import_startup_seconds", 0) for r in v
                    ),
                )
                for k, v in groups.items()
            }
        breakdown.append(row)
        p = root / "structured-checkpoints.json"
        if p.exists():
            value = json.loads(p.read_text())
            checkpoints.append(
                dict(
                    cell=trial["cell"],
                    expected=value["expected"],
                    native=value["native"],
                    delivered=value["delivered"],
                    final_native_answer_sha256=hashlib.sha256(
                        json.dumps(value["final"], sort_keys=True).encode()
                    ).hexdigest(),
                    artifact_sha256=sha(p),
                    private_artifact=str(p),
                    availability=trial["result"].get("first_native_correct_seconds"),
                    delivery=trial["result"].get("first_delivered_correct_seconds"),
                )
            )
            requests = root / "requests.json"
            seen = set()
            responses = []
            for request in json.loads(requests.read_text()):
                for message in request["payload"].get("messages", []):
                    content = str(message.get("content", ""))
                    key = message.get("tool_call_id")
                    if (
                        message.get("role") != "tool"
                        or "native-answers-v15" not in content
                        or key in seen
                    ):
                        continue
                    seen.add(key)
                    error = None
                    try:
                        json.loads(content[content.index("{") :])
                    except (ValueError, TypeError) as failure:
                        error = str(failure)
                    responses.append(
                        dict(
                            call_id=key,
                            first_observed_monotonic=request["monotonic"],
                            characters=len(content),
                            truncated=content.endswith("[TRUNCATED]"),
                            parse_error=error,
                            sha256=hashlib.sha256(content.encode()).hexdigest(),
                        )
                    )
            checkpoints[-1]["actual_tool_answer_envelopes"] = responses
            checkpoints[-1]["transport_limit"] = 5000
            checkpoints[-1]["delivery_diagnosis"] = (
                "Actual iter.metta MAX_TOOL_OUTPUT_CHARS=5000 truncates JSON; absence of a parsed complete answer is a delivery failure, not missing native evidence. Output limit and frozen main harness are unchanged."
            )
    write(
        "runtime-breakdown",
        dict(
            records=breakdown,
            missing="Exact token CPU kernel timing and subsecond process exit tails are unavailable; sampled CPU and native preparation/RPC counters are reported.",
        ),
    )
    write(
        "structured-main-checkpoints",
        dict(
            records=checkpoints,
            scope="Authored same-prefix fixtures through actual Iter main with deterministic local transport; not independent labels or live generative quality",
        ),
    )
    for name in ["structured-reference-preflight", "structured-selected-recovery"]:
        p = ROOT / name / "results.json"
        if p.exists():
            write(name, json.loads(p.read_text()))
    write("correction-provenance-audit", read("corrected-provenance-verification.json"))


def resources():
    jobs = []
    samples = []
    cpu = {}
    events = []
    cleanup = []
    for p in sorted((ROOT / "jobs").glob("*.json")):
        r = json.loads(p.read_text())
        if "status" not in r or "command" not in r:
            continue
        r["expected_fault"] = r["name"] == "monitor-loss-target"
        log = p.with_suffix(".log")
        if r["status"] == "FAILED" and log.exists():
            lines = log.read_text().splitlines()
            diagnostics = [
                line
                for line in lines
                if line.startswith(
                    (
                        "FileNotFoundError:",
                        "AssertionError:",
                        "ValueError:",
                        "RuntimeError:",
                        "OSError:",
                        "TimeoutError:",
                    )
                )
            ]
            r["diagnostic"] = (
                diagnostics[-1][:300]
                if diagnostics
                else "Nonzero exit or interruption; private log retained"
            )
            r["log_sha256"] = sha(log)
        jobs.append(r)
        sample = p.with_suffix(".samples.jsonl")
        if sample.exists():
            samples.extend(json.loads(line) for line in sample.read_text().splitlines())
        obs = p.with_suffix(".observations.jsonl")
        if obs.exists():
            for line in obs.read_text().splitlines():
                o = json.loads(line)
                for pid, value in o.get("cumulative_cpu_seconds", {}).items():
                    cpu[pid] = max(value, cpu.get(pid, 0))
                if o["operation"] != "process_sample":
                    events.append(dict(job=r["name"], **o))
        receipt = p.with_suffix(".cleanup.receipt")
        if receipt.exists():
            cleanup.append(dict(job=r["name"], **json.loads(receipt.read_text())))
    partial = []
    for folder in [
        "development-pilot",
        "development-pilot-recovery",
        "development-independent",
        "development-independent-recovery",
        "development-independent-v151",
        "development-joint-v151",
        "roles-regression15",
    ]:
        rows = [
            json.loads(p.read_text())
            for p in (ROOT / folder / "records").glob("*.json")
        ]
        partial.append(
            dict(
                attempt=folder,
                cells=len(rows),
                reused_cells=sum(bool(r.get("reused_completed_cell")) for r in rows),
                known_forwards=sum(
                    r.get("new_forwards", 0)
                    for r in rows
                    if not r.get("reused_completed_cell")
                ),
                failed_cells=[
                    dict(
                        id=r["id"],
                        arm=r["arm"],
                        failure=r.get("failure"),
                        pending=r.get("pending"),
                    )
                    for r in rows
                    if r.get("failure") or r.get("pending")
                ],
                incomplete_counter_tail=folder
                in ["development-independent", "development-independent-recovery"],
            )
        )
    write(
        "resource-ledger",
        dict(
            jobs=jobs,
            limits=read("resource-limits.json"),
            primary_window=read("primary-tier.json"),
            numerical_window=read("numerical-tier.json"),
            maximum_registered_rss=max(s["rss_bytes"] for s in samples),
            maximum_new_artifacts=max(s["artifact_bytes"] for s in samples),
            minimum_free_disk=min(s["free_bytes"] for s in samples),
            maximum_sampling_gap=max(s["gap_seconds"] for s in samples),
            samples=len(samples),
            sampled_cpu_seconds=sum(cpu.values()),
            sampled_cpu_by_root_pid=cpu,
            cpu_limitations="Max sampled cumulative root-process CPU, deduplicated across overlapping supervisors. Nested monitor fault roots can double count a few seconds. Baseline/early C14 supervisor CPU and final subsecond tails are missing; not exact total CPU.",
            api_spend_usd=0,
            paid_gpu_spend_usd=0,
            cleanup=cleanup,
        ),
    )
    write(
        "failure-census",
        dict(
            jobs=[r for r in jobs if r["status"] != "COMPLETED"],
            native_attempts=partial,
            monitor_observations=events,
            policy="Every attempt retained; schema3 fresh reruns are primary. Intentional monitor fault is expected. Failed semantic fixtures/runtime are reported separately from supervisor exit status.",
        ),
    )


def costs():
    roles = []
    for folder in [
        "development-pilot-recovery",
        "development-independent",
        "development-independent-recovery",
        "development-independent-v151",
        "development-joint-v151",
        "roles-regression15",
    ]:
        root = ROOT / folder
        rows = [json.loads(p.read_text()) for p in (root / "records").glob("*.json")]
        result = (
            json.loads((root / "results.json").read_text())
            if (root / "results.json").exists()
            else {}
        )
        operations = defaultdict(list)
        transactions = 0
        for path in (root / "stores").glob("*/journal.jsonl"):
            for line in path.open():
                request = json.loads(line)["request"]
                transactions += 1
                for atom in request.get("add", []):
                    if (
                        len(atom) > 4
                        and atom[0] == "Proposal"
                        and atom[2] == "OPERATION_COST"
                    ):
                        operations[atom[4][0]].append(atom[4][1])
        roles.append(
            dict(
                attempt=folder,
                completed_cells=len(rows),
                reused_cells=sum(bool(r.get("reused_completed_cell")) for r in rows),
                forwards=result.get(
                    "forwards",
                    sum(
                        r.get("new_forwards", 0)
                        for r in rows
                        if not r.get("reused_completed_cell")
                    ),
                ),
                tokens=result.get("tokens"),
                incomplete_tail=not bool(result),
                journal_transactions=transactions,
                native_operation_seconds={
                    k: dict(count=len(v), seconds=sum(v)) for k, v in operations.items()
                },
                native_query_rpc_count=None,
                missing="Offline run() detail receipts and standalone pooling/readout/assignment wall time were not retained; operation elapsed totals and solver expansions are available. Interrupted tails remain unknown.",
            )
        )
    workers = []
    paths = [
        ROOT / "structured-reference-preflight",
        ROOT / "structured-selected-recovery",
        ROOT / "frozen-parity",
    ]
    paths += [p for p in (ROOT / "runtime").glob("*") if p.is_dir()]
    for root in paths:
        path = root / "trace.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        workers.append(
            dict(
                attempt=root.name,
                forwards=sum(
                    r.get("forwards", 0)
                    for r in rows
                    if r["phase"] == "operation_prepare"
                ),
                tokens=sum(
                    r.get("tokens", 0)
                    for r in rows
                    if r["phase"] == "operation_prepare"
                ),
                native_rpc_count=sum(r["phase"] == "native_rpc" for r in rows),
                native_rpc_seconds=sum(
                    r.get("seconds", 0) for r in rows if r["phase"] == "native_rpc"
                ),
                rpc_errors=sum(
                    r["phase"] == "native_rpc" and not r.get("ok", True) for r in rows
                ),
                preparation_count=sum(r["phase"] == "operation_prepare" for r in rows),
                trace_sha256=sha(path),
            )
        )
    extra = dict(
        neural_verification=read("frozen-neural/results.json")["forwards"],
        fault_verification=read("frozen-faults/results.json")["forwards"],
        offline_parity=read("frozen-parity/results.json")["fresh_offline_forwards"],
    )
    write(
        "neural-cost-ledger",
        dict(
            role_attempts=roles,
            worker_attempts=workers,
            additional_forwards=extra,
            known_forwards_lower_bound=sum(r["forwards"] for r in roles)
            + sum(r["forwards"] for r in workers)
            + sum(extra.values()),
            feature_preparation=read("matched-features/receipt.json"),
            fits=read("role-fits/fits.json"),
            missing="Interrupted operation tails and unit-test forward counters unavailable; failed startup before model use is not inferred as measured compute zero. Report generation and bookkeeping CPU are not independently sampled. No isolated latency claim from ordered shared-encoder development arms.",
        ),
    )


if __name__ == "__main__":
    components()
    relations()
    runtime()
    resources()
    costs()
