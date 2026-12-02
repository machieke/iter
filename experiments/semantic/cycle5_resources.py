"""Sample identified Cycle 5 processes and enforce declared inference ceilings."""

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save

INFERENCE_MODULES = {
    "cycle5_visibility",
    "cycle5_native_sweep",
    "cycle5_extract",
    "cycle5_encoder_diagnostics",
    "cycle5_highwidth",
    "cycle5_runtime",
    "cycle5_latency",
    "cycle5_threads",
}


def artifact_bytes(root):
    # Atomic shard renames can make du report a disappearing .tmp file.
    # Three bounded attempts fit within the two-second deadline guard.
    for attempt in range(3):
        try:
            output = subprocess.check_output(
                ["du", "-s", "-B1", str(root)],
                text=True,
                stderr=subprocess.PIPE,
                timeout=0.5,
            )
            return int(output.split()[0]), attempt + 1
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            if attempt == 2:
                raise


def stop_unmeasured(entries, root, stops, error):
    utc = datetime.now(timezone.utc).isoformat()
    for item in entries:
        if item["module"].rsplit(".", 1)[-1] in INFERENCE_MODULES:
            try:
                os.kill(item["pid"], signal.SIGTERM)
            except ProcessLookupError:
                continue
            stops.append(
                dict(**item, reason="resource measurement unavailable", utc=utc)
            )
    save(
        Path(root) / "deadline-enforcement.json",
        dict(stops=stops, measurement_error=str(error), failed_closed_utc=utc),
    )


def processes():
    result = []
    all_processes = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            fields = dict(
                line.split(":", 1)
                for line in (path / "status").read_text().splitlines()
                if ":" in line
            )
            all_processes[int(path.name)] = dict(
                parent=int(fields["PPid"].strip()),
                rss_kib=int(fields.get("VmRSS", "0 kB").split()[0]),
            )
            args = (path / "cmdline").read_bytes().decode().split("\0")
            if "-m" not in args:
                continue
            module = args[args.index("-m") + 1]
            if not module.startswith("experiments.semantic.cycle5_"):
                continue
            fields = dict(
                line.split(":", 1)
                for line in (path / "status").read_text().splitlines()
                if ":" in line
            )
            model = int(args[args.index("--model") + 1]) if "--model" in args else None
            result.append(
                dict(
                    pid=int(path.name),
                    module=module,
                    model=model,
                    rss_kib=int(fields.get("VmRSS", "0 kB").split()[0]),
                )
            )
        except (OSError, ValueError, IndexError, UnicodeError):
            continue
    known = {item["pid"]: item for item in result}
    while True:
        additions = []
        for pid, item in all_processes.items():
            if pid not in known and item["parent"] in known:
                owner = known[item["parent"]]
                additions.append(
                    dict(
                        pid=pid,
                        module=owner["module"],
                        model=owner["model"],
                        rss_kib=item["rss_kib"],
                        descendant=True,
                    )
                )
        if not additions:
            break
        result.extend(additions)
        known.update({item["pid"]: item for item in additions})
    return result


def run(root):
    root = Path(root)
    started = datetime.now(timezone.utc).isoformat()
    existing = root / "deadline-enforcement.json"
    stops = (
        json.loads(existing.read_text()).get("stops", []) if existing.exists() else []
    )
    while not (root / "stop-resource-monitor").exists():
        entries = processes()
        rss = sum(x["rss_kib"] for x in entries)
        try:
            disk, attempts = artifact_bytes(root)
            stat = os.statvfs(root)
        except (subprocess.SubprocessError, OSError, ValueError, IndexError) as error:
            stop_unmeasured(entries, root, stops, error)
            raise
        free = stat.f_bavail * stat.f_frsize
        sample = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            rss_kib=rss,
            artifact_physical_bytes=disk,
            disk_measurement_attempts=attempts,
            free_bytes=free,
            processes=entries,
        )
        with (root / "resource-samples.jsonl").open("a") as f:
            f.write(json.dumps(sample) + "\n")
        upcoming_deadlines = []
        for item in entries:
            if item["module"].rsplit(".", 1)[-1] not in INFERENCE_MODULES:
                continue
            tier_path = root / (
                "highwidth-tier.json"
                if (item["model"] or 0) >= 3
                else "primary-tier.json"
            )
            tier = json.loads(tier_path.read_text()) if tier_path.exists() else {}
            deadline = (
                datetime.fromisoformat(tier["deadline"]).timestamp() if tier else 0
            )
            if deadline > time.time():
                upcoming_deadlines.append(deadline)
            reason = (
                "deadline (2-second conservative guard)"
                if time.time() >= deadline - 2
                else "rss ceiling"
                if rss * 1024 > 48 * 1024**3
                else "disk ceiling"
                if disk > 60 * 1024**3 or free < 25 * 1024**3
                else None
            )
            if reason:
                try:
                    os.kill(item["pid"], signal.SIGTERM)
                except ProcessLookupError:
                    continue
                stops.append(dict(**item, reason=reason, utc=sample["utc"]))
                save(
                    root / "deadline-enforcement.json",
                    dict(
                        start=started,
                        stops=stops,
                        scope="Identified Cycle 5 module roots and discovered descendants; sampled summed RSS may double-count shared pages, not a continuous cgroup peak",
                    ),
                )
        # Wake for the deadline itself even when it falls between resource samples.
        delay = (
            min(20, max(0.05, min(upcoming_deadlines) - 2 - time.time()))
            if upcoming_deadlines
            else 20
        )
        time.sleep(delay)
    save(
        root / "deadline-enforcement.json",
        dict(
            start=started,
            stops=stops,
            scope="Identified Cycle 5 module roots and discovered descendants; sampled summed RSS may double-count shared pages, not a continuous cgroup peak",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
