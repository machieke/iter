"""Supervised research commands with a renewable resource lease and fixed deadline."""

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save


def utc():
    return datetime.now(timezone.utc).isoformat()


def sample_processes(roots):
    table = {}
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(
                line.split(":", 1)
                for line in path.read_text().splitlines()
                if ":" in line
            )
            table[int(path.parent.name)] = (
                int(fields["PPid"]),
                int(fields.get("VmRSS", "0 kB").split()[0]) * 1024,
            )
        except (OSError, ValueError):
            continue
    owned = set(roots)
    while True:
        extra = {pid for pid, (parent, _) in table.items() if parent in owned} - owned
        if not extra:
            break
        owned.update(extra)
    return sum(table.get(pid, (0, 0))[1] for pid in owned), sorted(owned & table.keys())


def disk_bytes(root):
    for attempt in range(3):
        try:
            value = subprocess.check_output(
                ["du", "-s", "-B1", str(root)],
                stderr=subprocess.PIPE,
                timeout=0.5,
                text=True,
            )
            return int(value.split()[0]), attempt + 1
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            if attempt == 2:
                raise


def start_stamp(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def check_lease(root, verification=False):
    root = Path(root)
    tier = json.loads((root / "primary-tier.json").read_text())
    deadline = tier["deadline_epoch"] - (0 if verification else 600)
    if time.time() >= deadline:
        raise TimeoutError(
            "Cycle 7 absolute inference deadline or ten-minute verification reserve"
        )
    lease = Path(os.environ["CYCLE7_RESOURCE_LEASE"])
    state = json.loads(lease.read_text())
    if not state["healthy"] or time.time() - state["epoch"] > 5:
        raise TimeoutError("Cycle 7 supervisor lease stale or unhealthy")
    return deadline, str(lease)


def run(root, name, command, inference=False, timeout=3600):
    root = Path(root).resolve()
    limits = json.loads((root / "resource-limits.json").read_text())
    jobs = root / "jobs"
    jobs.mkdir(exist_ok=True)
    old = jobs / (name + ".json")
    if old.exists():
        raise ValueError("Job names are immutable; use an explicit new attempt name")
    tier = root / ("primary-tier.json" if inference else "numerical-tier.json")
    hours = limits["primary_inference_hours" if inference else "cache_numerical_hours"]
    if not tier.exists():
        start = time.time()
        save(
            tier,
            dict(
                start_utc=utc(),
                start_epoch=start,
                deadline_epoch=start + hours * 3600,
                hours=hours,
                includes=(
                    "All new neural forwards, retries and verification; no reset"
                    if inference
                    else "All cached numerical experiments and retries; no reset"
                ),
            ),
        )
    deadline = (
        min(time.time() + timeout, json.loads(tier.read_text())["deadline_epoch"])
        if tier.exists()
        else time.time() + timeout
    )
    if deadline <= time.time():
        raise TimeoutError("Declared inference tier is already closed")
    lease = jobs / (name + ".lease.json")
    save(lease, dict(epoch=time.time(), healthy=True))
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        CYCLE7_RESOURCE_LEASE=str(lease),
    )
    record = dict(
        name=name,
        command=command,
        inference=inference,
        started_utc=utc(),
        deadline_epoch=deadline,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        status="RUNNING",
    )
    started = time.monotonic()
    failure = None
    peak = 0
    max_gap = 0
    previous = time.time()
    count = 0
    with (jobs / (name + ".log")).open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        record.update(pid=process.pid, start_stamp=start_stamp(process.pid))
        save(old, record)
        try:
            while process.poll() is None:
                roots = []
                for p in jobs.glob("*.json"):
                    if p.name.endswith(".lease.json"):
                        continue
                    job = json.loads(p.read_text())
                    if (
                        job.get("status") == "RUNNING"
                        and start_stamp(job["pid"]) == job["start_stamp"]
                    ):
                        roots.append(job["pid"])
                memory, pids = sample_processes(roots)
                disk, attempts = disk_bytes(root)
                stat = os.statvfs(root)
                free = stat.f_bavail * stat.f_frsize
                epoch = time.time()
                gap = epoch - previous
                previous = epoch
                max_gap = max(max_gap, gap)
                peak = max(peak, memory)
                count += 1
                healthy = (
                    epoch < deadline
                    and memory <= limits["aggregate_rss_bytes"]
                    and disk <= limits["new_artifact_bytes"]
                    and free >= limits["minimum_free_disk_bytes"]
                    and gap <= limits["maximum_sampling_gap_seconds"]
                )
                sample = dict(
                    utc=utc(),
                    epoch=epoch,
                    rss_bytes=memory,
                    artifact_bytes=disk,
                    free_bytes=free,
                    pids=pids,
                    disk_attempts=attempts,
                    gap_seconds=gap,
                    healthy=healthy,
                )
                with (jobs / (name + ".samples.jsonl")).open("a") as f:
                    f.write(json.dumps(sample) + "\n")
                save(lease, dict(epoch=epoch, healthy=healthy))
                if not healthy:
                    raise RuntimeError(
                        "Declared time, RSS, disk or sampling-gap limit reached"
                    )
                time.sleep(min(1, max(0.01, deadline - time.time())))
        except BaseException as error:
            failure = type(error).__name__ + ": " + str(error)
            save(lease, dict(epoch=time.time(), healthy=False, error=failure))
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        finally:
            save(lease, dict(epoch=time.time(), healthy=False, finished=True))
    record.update(
        status="COMPLETED" if process.returncode == 0 and failure is None else "FAILED",
        exit_code=process.returncode,
        failure=failure,
        completed_utc=utc(),
        seconds=time.monotonic() - started,
        peak_sampled_rss_bytes=peak,
        samples=count,
        max_sample_gap_seconds=max_gap,
    )
    save(old, record)
    print(json.dumps(record), flush=True)
    if record["status"] != "COMPLETED":
        raise RuntimeError(f"Job {name} failed; preserved {old}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--name", required=True)
    p.add_argument("--inference", action="store_true")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        p.error("A child command is required")
    run(a.root, a.name, command, a.inference, a.timeout)
