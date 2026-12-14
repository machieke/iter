"""Operational repair: tolerate vanished files, retain strict limits and sample CPU.

Uses the original supervisor and unchanged absolute leases/deadlines. No semantic
code, corpus, model, threshold, or gate changes. Files that disappeared contribute
zero current allocated blocks; all other stat errors remain fail-closed.
"""

import argparse
import json
import os
import stat
import time
from pathlib import Path
from . import cycle8_resources as engine


def disk_bytes(root):
    start = time.monotonic()
    total = 0
    seen = set()
    pending = [Path(root)]
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
        except FileNotFoundError:
            if path == Path(root):
                raise
            continue
        key = (info.st_dev, info.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += info.st_blocks * 512
        if stat.S_ISDIR(info.st_mode):
            try:
                with os.scandir(path) as entries:
                    pending.extend(Path(e.path) for e in entries)
            except FileNotFoundError:
                pass
        if time.monotonic() - start > 2:
            raise TimeoutError("Bounded allocated-block scan exceeded 2s")
    return total, 1


def cpu_sample(roots, pids):
    table = {}
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            table[pid] = (
                int(fields[1]),
                sum(int(fields[i]) for i in [11, 12, 13, 14])
                / os.sysconf("SC_CLK_TCK"),
            )
        except (OSError, ValueError, IndexError):
            continue
    totals = {pid: 0 for pid in roots}
    for pid, (_, value) in table.items():
        ancestor = pid
        visited = set()
        while ancestor not in totals and ancestor in table and ancestor not in visited:
            visited.add(ancestor)
            ancestor = table[ancestor][0]
        if ancestor in totals:
            totals[ancestor] += value
    return totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--inference", action="store_true")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--cwd")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    root = Path(a.root).resolve()
    original = engine.sample_processes
    last = {}

    def sample(roots):
        rss, pids = original(roots)
        for pid, value in cpu_sample(roots, pids).items():
            last[str(pid)] = max(value, last.get(str(pid), 0))
        target = root / "jobs" / (a.name + ".cpu.json")
        # Suffix is intentionally .cpu.jsonl: the original jobs scanner admits only
        # schema-compatible top-level job JSON, while separate telemetry is JSONL.
        target = target.with_suffix(".jsonl")
        with target.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        epoch=time.time(),
                        cumulative_cpu_seconds=last,
                        scope="Sampled own plus reaped-child CPU; final subsecond shutdown tail may be absent",
                    )
                )
                + "\n"
            )
        return rss, pids

    engine.disk_bytes = disk_bytes
    engine.sample_processes = sample
    if a.cwd:
        os.chdir(a.cwd)
    command = a.command[1:] if a.command and a.command[0] == "--" else a.command
    engine.run(root, a.name, command, a.inference, a.timeout)


if __name__ == "__main__":
    main()
