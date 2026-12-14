"""Read-only Cycle 14 resource/attempt accounting; incomplete counters stay explicit."""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .cycle14_report import DOCS, ROOT, digest, public, read


FAILURES = {
    "role-development-pilot": "Profile output parent directory absent; repaired before freeze.",
    "role-oracles": "Oracle serialization repeated role keys; grouped Participants before freeze.",
    "role-oracles-repair": "Oracle duplicated one occurrence identity with differing kind payloads; merged kinds before freeze.",
    "integrated-native-reference": "Stale guard correctly raised stale_required_atom but harness expected the wrong exception; expectation repaired before freeze.",
    "historical-component-control": "Compared nondeterministic seconds in historical summary; excluded seconds only and reproduced all semantic summaries exactly before final reporting.",
    "roles-fresh-final": "Original du monitor failed; 40 complete triplets plus two records retained; fixed source partition resumed under repaired monitor.",
    "runtime-matrix": "Original du monitor failed after 14 complete trials; idle-restart-1 interrupted and nine cells unstarted. All-attempt progress fails; recovery remains separate.",
    "supplemental-cpu-accounting": "Optional psutil sampler could not import unavailable dependency; replaced with standard-library proc sampling.",
    "supplemental-native-error-audit": "Diagnostic incorrectly required a role-local receipt even when no automatic composition was emitted. Corrected diagnostic records missing role-local views explicitly; frozen scores unchanged.",
    "integrated-components-regression": "Controlled termination after durable first-nine-source partition; remaining fixed partitions execute separately. Any partial duplicate work retained.",
}


def sanitized(value):
    if isinstance(value, dict):
        return {k: sanitized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    if isinstance(value, str):
        return value.replace(str(Path.cwd()), "<repo>")
    return value


def jobs_and_resources():
    jobs = [
        read(p)
        for p in sorted((ROOT / "jobs").glob("*.json"))
        if not p.name.endswith(".lease.json")
    ]
    assert all(j["status"] != "RUNNING" for j in jobs), (
        "Finish jobs before final accounting"
    )
    samples = []
    for path in (ROOT / "jobs").glob("*.samples.jsonl"):
        samples.extend(json.loads(line) for line in path.read_text().splitlines())
    cpu = {}
    for path in (ROOT / "jobs").glob("*.cpu.jsonl"):
        for line in path.read_text().splitlines():
            for pid, value in json.loads(line)["cumulative_cpu_seconds"].items():
                cpu[pid] = max(cpu.get(pid, 0), value)
    attempts = []
    for job in jobs:
        log = ROOT / "jobs" / (job["name"] + ".log")
        attempt = dict(
            job,
            sampled_cpu_seconds=cpu.get(str(job["pid"])),
            log_sha256=digest(log),
            classification=FAILURES.get(job["name"])
            if job["status"] == "FAILED"
            else None,
        )
        if job["status"] == "FAILED":
            lines = log.read_text().splitlines()
            attempt["last_diagnostic"] = next(
                (
                    x
                    for x in reversed(lines)
                    if any(s in x for s in ["Error:", "AssertionError:"])
                ),
                job.get("failure"),
            )
        attempts.append(sanitized(attempt))
    times = {}
    for path in (ROOT / "cpu-ledger").glob("*.txt"):
        text = path.read_text()
        values = {
            name: float(match.group(1))
            for name, pattern in [
                ("user_seconds", r"User time \(seconds\): ([\d.]+)"),
                ("system_seconds", r"System time \(seconds\): ([\d.]+)"),
            ]
            if (match := re.search(pattern, text))
        }
        times[path.name] = dict(values, sha256=digest(path))
    plan = read(DOCS / "cycle-14-resource-plan.json")
    end = max(datetime.fromisoformat(j["completed_utc"]).timestamp() for j in jobs)
    result = dict(
        plan=plan,
        jobs=len(jobs),
        statuses=dict(Counter(j["status"] for j in jobs)),
        started_utc=plan["start_utc"],
        final_job_completed_utc=datetime.fromtimestamp(end).isoformat() + "Z",
        elapsed_makespan_seconds=end - plan["start_epoch"],
        overlapping_job_wall_sum_seconds=sum(j["seconds"] for j in jobs),
        peak_aggregate_registered_rss_bytes=max(s["rss_bytes"] for s in samples),
        peak_cycle_artifact_bytes=max(s["artifact_bytes"] for s in samples),
        minimum_free_disk_bytes=min(s["free_bytes"] for s in samples),
        maximum_sample_gap_seconds=max(s["gap_seconds"] for s in samples),
        unhealthy_samples=sum(not s["healthy"] for s in samples),
        samples=len(samples),
        monitor_failures=[j["name"] for j in jobs if j.get("failure")],
        sampled_cpu_by_job={j["name"]: cpu.get(str(j["pid"])) for j in jobs},
        sampled_cpu_seconds_available_sum=sum(cpu.get(str(j["pid"]), 0) for j in jobs),
        jobs_without_cpu_samples=[j["name"] for j in jobs if str(j["pid"]) not in cpu],
        supplemental_gnu_time=times,
        cost_usd=dict(paid_api=0, paid_gpu=0, purchased_annotation=0),
        complete_cost_accounting=False,
        limits="RSS is sampled aggregate, not a sum of per-job peaks; wall job sums overlap. CPU counters were added after original jobs began and are absent for earlier completed jobs. Samples can omit shutdown/orphan tails. Monitor errors are retained and prevent a claim of uninterrupted complete accounting. Local CPU/electricity/engineering are unmetered; zero paid spend is not zero computation cost.",
    )
    public("resource-ledger", result)
    public(
        "failed-attempts",
        dict(
            attempts=attempts,
            failures=[a for a in attempts if a["status"] == "FAILED"],
            all_attempts_retained=True,
            runtime_trial_failures=read(DOCS / "cycle-14-runtime-attempts.json")[
                "failed_cell_outcomes"
            ],
            invalidated_diagnostic_outputs=[
                dict(
                    job="supplemental-native-error-audit-empty-composition",
                    original_path=".semantic/cycle-14/native-error-audit-kind-field-invalid.json",
                    reason="Role-kind reporting read Occurrence's offset convention instead of REGISTRATION metadata; character counts invalid. Relation metrics independently matched and were reused. Repaired role diagnostic queries typed REGISTRATION kinds; all original data retained.",
                    replacement_job="supplemental-native-error-audit-registration-kinds",
                )
            ],
            resource_contract_complete=False,
            scope="Immutable supervisor attempts; repaired attempts do not replace failed evidence",
        ),
    )


def neural():
    records = []
    # One row per execution, including pilots and both interrupted/recovery jobs.
    for directory, filename in [
        ("role-train-encoding", "summary.json"),
        ("role-development-encoding", "summary.json"),
        ("role-development", "results.json"),
        ("role-development-pilot-repair", "results.json"),
        ("roles-final-recovery", "results.json"),
        ("components-pilot", "results.json"),
        *[(f"components-regression-shard-{i}", "results.json") for i in range(1, 4)],
        ("fresh-neural", "results.json"),
    ]:
        path = ROOT / directory / filename
        data = read(path)
        records.append(
            dict(
                path=str(path),
                forwards=data["forwards"],
                tokens=data.get("tokens"),
                counter_scope="Complete execution summary",
                sha256=digest(path),
            )
        )
    for directory in ["roles-final", "components-regression"]:
        files = list((ROOT / directory / "records").glob("*.json"))
        records.append(
            dict(
                path=str(ROOT / directory),
                forwards=sum(read(p)["new_forwards"] for p in files),
                tokens=None,
                counter_scope="Completed per-arm records in interrupted/stopped original job; partial unpublished work may be absent",
            )
        )
    # Runtime tracing stores cumulative progress per process and per-operation deltas.
    for path in sorted(ROOT.rglob("trace.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        progress = defaultdict(lambda: [0, 0])
        prepare = defaultdict(lambda: [0, 0])
        for row in rows:
            for i, key in enumerate(["forwards", "tokens"]):
                if row.get("phase") == "progress":
                    progress[row["pid"]][i] = max(
                        progress[row["pid"]][i], row.get(key, 0)
                    )
                if row.get("phase") == "operation_prepare":
                    prepare[row["pid"]][i] += row.get(key, 0)
        values = [
            sum(
                max(progress[p][i], prepare[p][i]) for p in set(progress) | set(prepare)
            )
            for i in range(2)
        ]
        records.append(
            dict(
                path=str(path),
                forwards=values[0],
                tokens=values[1],
                counter_scope="Per-process max of cumulative progress and summed prepare deltas; interrupted/pre-trace startup tail can be missing",
                sha256=digest(path),
            )
        )
    for name in [
        "integrated-pilot",
        "fresh-parity-reference",
        "fresh-parity-role-only",
        "fresh-parity-relation-only",
    ]:
        path = ROOT / name / "results.json"
        d = read(path)
        records.append(
            dict(
                path=str(path),
                forwards=d["fresh_offline_forwards"],
                tokens=None,
                counter_scope="Offline parity side only; worker side counted through trace above",
            )
        )
    for name in [
        "native-reference-guard-repair",
        "fresh-native-role-only",
        "fresh-native-relation-only",
    ]:
        path = ROOT / name / "results.json"
        d = read(path)
        records.append(
            dict(
                path=str(path),
                forwards=sum(d["cache_eviction_restoration_forwards"]),
                tokens=None,
                counter_scope="Retained/rebuilt scenario counters; additional fault-path forwards were not recorded by frozen harness",
            )
        )
    public(
        "neural-ledger",
        dict(
            records=records,
            observed_forwards_lower_bound=sum(r["forwards"] for r in records),
            observed_tokens_lower_bound=sum(r["tokens"] or 0 for r in records),
            complete_counter_coverage=False,
            missing="Original failed native scenario and partially completed operations may lack forward/token counters. Fault-path forwards in successful native scenarios were not included by frozen summary. Pooling/candidate scans are recorded where source cost dictionaries exist, not universally. Do not treat observed lower bounds as complete totals.",
            reuse="Same pinned BGE/Late Chunking states serve new role/relation features; extra training/development/final verification inference explicitly charged. Cached relation fits/oracles use zero new encoder calls.",
        ),
    )


def manifest():
    selected = []
    for pattern in [
        "*/results.json",
        "*/summary.json",
        "*/numerical-results.json",
        "*.json",
        "jobs/*.json",
        "jobs/*.log",
        "jobs/*.samples.jsonl",
        "jobs/*.cpu.jsonl",
    ]:
        selected.extend(ROOT.glob(pattern))
    output = []
    locks = {}
    for dataset in ["role", "component"]:
        locks.update(read(ROOT / f"{dataset}-data-lock.json")["artifacts"])
    for p in sorted(set(selected)):
        if p.name in {"artifact-files.jsonl"}:
            continue
        sealed = p.stat().st_mode & 0o777 == 0
        output.append(
            dict(
                path=str(p),
                bytes=p.stat().st_size,
                sha256=locks[p.name] if sealed else digest(p),
                verification="Sealed label hash independently reconstructed in frozen verification"
                if sealed
                else "Direct SHA256",
            )
        )
    public(
        "artifact-manifest",
        dict(
            records=output,
            scope="Selected raw results, corpus/label locks, summary and every immutable job log/sample/receipt. Large licensed text/features/models/journals remain ignored and are referenced by locks; reports contain no raw corpus text.",
            private_root=str(ROOT),
            public_files=[str(p) for p in sorted(DOCS.glob("cycle-14-*"))],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["resources", "neural", "manifest", "all"], required=True
    )
    mode = parser.parse_args().mode
    for name, fn in [
        ("resources", jobs_and_resources),
        ("neural", neural),
        ("manifest", manifest),
    ]:
        if mode in {name, "all"}:
            fn()
