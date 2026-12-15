"""Post-freeze receipt reporting. No inference, selection or evaluator changes."""

import json
import sqlite3
from pathlib import Path
from collections import defaultdict
from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha

ROOT = Path(".semantic/cycle-16")
PUBLIC = Path("docs/semantic-perception")


def load(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )


def resources():
    jobs = []
    samples = []
    cpu = {}
    cleanup = []
    events = []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        row = load(path)
        if "command" not in row:
            continue
        row["receipt_sha256"] = sha(path)
        log = path.with_suffix(".log")
        if log.exists():
            row["log_sha256"] = sha(log)
        jobs.append(row)
        samples += lines(path.with_suffix(".samples.jsonl"))
        for item in lines(path.with_suffix(".observations.jsonl")):
            for pid, value in item.get("cumulative_cpu_seconds", {}).items():
                cpu[pid] = max(cpu.get(pid, 0), value)
            if item.get("operation") != "process_sample":
                events.append(dict(job=row["name"], **item))
        clean = path.with_suffix(".cleanup.receipt")
        if clean.exists():
            cleanup.append(dict(job=row["name"], **load(clean)))
    save(
        PUBLIC / "cycle-16-resource-ledger.json",
        dict(
            jobs=jobs,
            limits=load(ROOT / "resource-limits.json"),
            primary_window=load(ROOT / "primary-tier.json"),
            numerical_window=load(ROOT / "numerical-tier.json"),
            maximum_registered_rss=max(s["rss_bytes"] for s in samples),
            maximum_new_artifacts=max(s["artifact_bytes"] for s in samples),
            minimum_free_disk=min(s["free_bytes"] for s in samples),
            maximum_sampling_gap=max(s["gap_seconds"] for s in samples),
            all_retained_samples_healthy=all(s["healthy"] for s in samples),
            samples=len(samples),
            sampled_cpu_seconds=sum(cpu.values()),
            cpu_limitations="Deduplicated maximum sampled cumulative root-process CPU across overlapping supervisors. Final subsecond/reaped tails and static editing/reporting/orchestration costs are incomplete; not exact total CPU.",
            api_spend_usd=0,
            paid_gpu_spend_usd=0,
            cleanup=cleanup,
            initial_admission="Root input filesystem below 20 GiB; no substantive job before /data admission",
            reporting_source_sha256=sha(__file__),
        ),
    )
    semantics = []
    for path in sorted(ROOT.glob("*/results.json")):
        value = load(path)
        for row in value.get("records", []):
            if (
                row.get("failure")
                or (row.get("native_check") or {}).get("correct") is False
                or row.get("job", {}).get("status") in {"failed", "cancelled"}
            ):
                semantics.append(
                    dict(
                        attempt=path.parent.name,
                        case=row.get("case", row.get("id")),
                        arm=row.get("arm"),
                        failure=row.get("failure"),
                        native_check=row.get("native_check"),
                        job=row.get("job"),
                    )
                )
        if "tool_calls" in value and (
            value.get("status") != "PASS"
            or not (value.get("native_check") or {}).get("correct")
            or not value.get("delivery_fidelity")
        ):
            semantics.append(
                dict(
                    attempt=path.parent.name,
                    status=value.get("status"),
                    native_check=value.get("native_check"),
                    delivery_fidelity=value.get("delivery_fidelity"),
                    errors=value.get("errors"),
                )
            )
    save(
        PUBLIC / "cycle-16-failure-census.json",
        dict(
            jobs=[j for j in jobs if j["status"] != "COMPLETED"],
            semantic_outcomes=semantics,
            monitor_observations=events,
            corrections=dict(
                initial_worker_pilot="Requested profile identity incorrectly used v14 prefix; fixed before development eligibility.",
                development_shared_reference_pilot="Reference links duplicated the same antecedent occurrence; deduplicated stable occurrence IDs before development lock.",
                immutable_assets_raw_scores="All checks completed but JSON report included PosixPath; fixed reporting serialization and reran before lock.",
                native_role_audit="Initial helper lacked PYTHONPATH; next helper incorrectly assumed all message Evidence belonged to its one event. Final read-only audit joins event Proposition→Assertion→Support→Evidence. No semantic change.",
            ),
            policy="Every attempt retained. Supervisor completion and semantic/delivery success are distinct; control failures are reported, not omitted.",
        ),
    )


def costs():
    rows = []
    for path in sorted(ROOT.glob("*/trace.jsonl")):
        data = lines(path)
        rpc = [r for r in data if r.get("phase") == "native_rpc"]
        workers = defaultdict(lambda: dict(forwards=0, tokens=0))
        for r in data:
            if r.get("phase") == "progress":
                for key in ["forwards", "tokens"]:
                    workers[r["pid"]][key] = max(workers[r["pid"]][key], r.get(key, 0))
        rows.append(
            dict(
                attempt=path.parent.name,
                native_rpc_calls=len(rpc),
                native_rpc_seconds=sum(r["seconds"] for r in rpc),
                native_rpc_max_seconds=max((r["seconds"] for r in rpc), default=None),
                native_rpc_failures=sum(not r["ok"] for r in rpc),
                observed_worker_forwards=sum(r["forwards"] for r in workers.values()),
                observed_worker_tokens=sum(r["tokens"] for r in workers.values()),
                counter_scope="Maximum cumulative progress counter per worker PID; interrupted tails may be absent",
                trace_sha256=sha(path),
            )
        )
    components = []
    for path in ROOT.glob("*components*/results.json"):
        value = load(path)
        if "forwards" in value:
            components.append(
                dict(
                    attempt=path.parent.name,
                    forwards=value["forwards"],
                    tokens=value["tokens"],
                )
            )
    main = []
    for path in sorted(ROOT.glob("*/requests.json")):
        result = path.parent / "results.json"
        if not result.exists():
            continue
        result = load(result)
        planned = {c["id"]: c for c in result["planned_calls"]}
        seen = {}
        for request in load(path):
            for item in request["payload"].get("messages", []):
                if item.get("role") == "tool" and item.get("tool_call_id") not in seen:
                    seen[item["tool_call_id"]] = str(item["content"])
        pages = []
        for cid, text in seen.items():
            if planned.get(cid, {}).get("action") != "answers":
                continue
            start = text.find("{")
            payload = text[start:] if start >= 0 else ""
            try:
                value = json.loads(payload)
                valid = True
            except ValueError:
                value = {}
                valid = False
            pages.append(
                dict(
                    call_id=cid,
                    json_valid=valid,
                    tool_envelope_characters=len(payload),
                    context_observation_characters=len(text),
                    status=value.get("status"),
                    complete=value.get("complete"),
                )
            )
        dynamic = lines(path.parent / "dynamic-trace.jsonl")
        categories = defaultdict(float)
        for item in dynamic:
            categories[item["function"]] += item["seconds"]
        milestones = all(
            k in result["stamps"]
            for k in ["main_exit", "native_terminal", "final_native_probe"]
        )
        with sqlite3.connect(
            "file:" + str((path.parent / "queue.sqlite3").resolve()) + "?mode=ro",
            uri=True,
        ) as db:
            db.row_factory = sqlite3.Row
            postmortem_jobs = [
                dict(r) for r in db.execute("SELECT message_id,status,error FROM jobs")
            ]
        main.append(
            dict(
                attempt=path.parent.name,
                answer_messages=pages,
                all_answer_envelopes_valid_bounded=bool(pages)
                and all(
                    p["json_valid"] and p["tool_envelope_characters"] <= 5000
                    for p in pages
                ),
                calls=result["tool_calls"],
                dynamic_seconds_by_function=dict(categories),
                dynamic_import_startup_seconds=sum(
                    r.get("import_startup_seconds", 0) for r in dynamic
                ),
                seconds=result["charged_completion_seconds"] if milestones else None,
                recorded_completion_value=result["charged_completion_seconds"],
                completion_value_meaning="MEASURED_LATEST_MILESTONE"
                if milestones
                else "241_SECOND_SENTINEL_FOR_MISSING_COMPLETION",
                observed_wall_seconds=result["seconds"],
                postmortem_jobs=postmortem_jobs,
                postmortem_scope="Read-only queue after trial cleanup; missing controller milestone is never replaced with a successful completion",
                cleanup_seconds=(
                    result["stamps"]["cleanup_completed"]
                    - result["charged_completion_seconds"]
                )
                if milestones
                else None,
                native_probe_seconds=sum(
                    r["cost_seconds"] for r in load(path.parent / "native-probes.json")
                ),
            )
        )
    save(
        PUBLIC / "cycle-16-costs.json",
        dict(
            worker_traces=rows,
            component_runs=components,
            main=main,
            main_observation_note="The existing agent context adds a 26-character Step timestamp label after enforcing MAX_TOOL_OUTPUT_CHARS on the tool return. JSON envelopes are bounded at 5000; context observations may be 5026. Later context pruning replaces earlier observations, so each actual response is counted at first receipt.",
            omissions="Full-suite neural counters, direct-owner native RPCs, tokenization totals outside reported encoder counters, transient process tails and static editing/reporting CPU are not fully instrumented. Consumer reconstruction is charged inside main callbacks but lacks a separate stage timer. No energy estimate. No new fits. Zero paid spend is not zero local cost.",
            reporting_source_sha256=sha(__file__),
        ),
    )


if __name__ == "__main__":
    resources()
    costs()
