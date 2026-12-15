"""Fixed-window supervision with observed-error retries and descendant cleanup."""

import argparse
import json
import os
import signal
import stat
import time
import hashlib
import subprocess
from pathlib import Path
from . import cycle8_resources as engine
from .cycle14_supervise import cpu_sample
from .cycle4_corpus import save


def disk_bytes(root, observe=lambda event: None):
    began = time.monotonic()
    for attempt in range(1, 3):
        total, seen, pending = 0, set(), [Path(root)]
        try:
            while pending:
                path = pending.pop()
                try:
                    info = path.lstat()
                except FileNotFoundError as error:
                    # The pinned vector publisher atomically renames <sha>.tmp
                    # to <sha>.npy. Observe the replacement inode, never zero.
                    if (
                        path.suffix != ".tmp"
                        or len(path.stem) != 64
                        or any(c not in "0123456789abcdef" for c in path.stem)
                    ):
                        raise
                    replacement = path.with_suffix(".npy")
                    info = replacement.lstat()
                    observe(
                        dict(
                            epoch=time.time(),
                            operation="atomic_vector_rename_reconciled",
                            path=str(path),
                            replacement=str(replacement),
                            error=repr(error),
                            allocated_blocks=info.st_blocks,
                            policy="Count observed replacement inode, deduplicate inode; missing replacement fails/retries",
                        )
                    )
                    path = replacement
                key = (info.st_dev, info.st_ino)
                if key in seen:
                    continue
                seen.add(key)
                total += info.st_blocks * 512
                if stat.S_ISDIR(info.st_mode):
                    with os.scandir(path) as entries:
                        pending.extend(Path(e.path) for e in entries)
                if time.monotonic() - began > 2:
                    raise TimeoutError(
                        "Disk observation exceeded two-second total bound"
                    )
            return total, attempt
        except FileNotFoundError as error:
            observe(
                dict(
                    epoch=time.time(),
                    operation="disk_scan",
                    path=str(path),
                    error=repr(error),
                    attempt=attempt,
                    policy="restart entire scan once; repeated loss fails",
                )
            )
            if attempt == 2 or path == Path(root):
                raise
    raise AssertionError("Unreachable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".semantic/cycle-16")
    parser.add_argument("--name", required=True)
    parser.add_argument("--inference", action="store_true")
    parser.add_argument("--verification", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--cwd")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    root = Path(a.root).resolve()
    jobs = root / "jobs"
    jobs.mkdir(exist_ok=True)
    tier = json.loads(
        (
            root / ("primary-tier.json" if a.inference else "numerical-tier.json")
        ).read_text()
    )
    available = tier["deadline_epoch"] - time.time() - (0 if a.verification else 1200)
    if available <= 0:
        raise TimeoutError("Cycle16 fixed window/reserved verification interval")
    original = engine.sample_processes
    descendants, last = {}, {}

    def observe(event):
        with (jobs / (a.name + ".observations.jsonl")).open("a") as f:
            f.write(json.dumps(event) + "\n")

    def sample(roots):
        rss, pids = original(roots)
        record = json.loads((jobs / (a.name + ".json")).read_text())
        _, owned = original([record["pid"]])
        for pid in owned:
            stamp = engine.start_stamp(pid)
            if stamp:
                descendants[pid] = stamp
        for pid, value in cpu_sample(roots, pids).items():
            last[str(pid)] = max(value, last.get(str(pid), 0))
        observe(
            dict(
                epoch=time.time(),
                operation="process_sample",
                cumulative_cpu_seconds=last,
                owned_pids=owned,
                cpu_completeness="sampled own plus reaped children; subsecond final tail may be absent",
            )
        )
        return rss, pids

    engine.disk_bytes = lambda path: disk_bytes(path, observe)
    engine.sample_processes = sample
    if a.cwd:
        os.chdir(a.cwd)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    source_files = [
        *Path("perception").glob("*.py"),
        *Path("experiments/semantic").glob("cycle16*.py"),
        Path("tools/semantic_atoms.py"),
        Path("utils.py"),
        Path("iter.metta"),
    ]
    save(
        jobs / (a.name + ".sources.receipt"),
        dict(
            source_hashes={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files
            },
            worktree_status=subprocess.check_output(
                ["git", "status", "--porcelain"], text=True
            ),
            captured_before_launch=True,
        ),
    )
    try:
        engine.run(root, a.name, command, a.inference, min(a.timeout, available))
    finally:

        def running(pid):
            try:
                state = (
                    Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                )
                return state != "Z" and engine.start_stamp(pid) == descendants[pid]
            except OSError:
                return False

        alive = [pid for pid, stamp in descendants.items() if running(pid)]
        term_sent = list(alive)
        for pid in alive:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        end = time.monotonic() + 2
        while alive and time.monotonic() < end:
            alive = [pid for pid in alive if running(pid)]
            time.sleep(0.05)
        killed = []
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except ProcessLookupError:
                pass
        end = time.monotonic() + 2
        while any(running(pid) for pid in alive) and time.monotonic() < end:
            time.sleep(0.05)
        save(
            jobs / (a.name + ".cleanup.receipt"),
            dict(
                known_children=len(descendants),
                term_sent=term_sent,
                kill_sent=killed,
                remaining=[pid for pid in alive if running(pid)],
                policy="PID/start-time guarded cleanup of observed own descendants, including separate sessions; final CPU tail incomplete",
            ),
        )


if __name__ == "__main__":
    main()
