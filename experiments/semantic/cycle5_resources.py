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


def processes():
    result = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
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
    return result


def run(root):
    root = Path(root)
    started = datetime.now(timezone.utc).isoformat()
    stops = []
    while not (root / "stop-resource-monitor").exists():
        entries = processes()
        rss = sum(x["rss_kib"] for x in entries)
        disk = int(
            subprocess.check_output(["du", "-s", "-B1", str(root)], text=True).split()[
                0
            ]
        )
        stat = os.statvfs(root)
        free = stat.f_bavail * stat.f_frsize
        sample = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            rss_kib=rss,
            artifact_physical_bytes=disk,
            free_bytes=free,
            processes=entries,
        )
        with (root / "resource-samples.jsonl").open("a") as f:
            f.write(json.dumps(sample) + "\n")
        for item in entries:
            if item["module"].rsplit(".", 1)[-1] not in {
                "cycle5_visibility",
                "cycle5_native_sweep",
                "cycle5_extract",
                "cycle5_encoder_diagnostics",
                "cycle5_highwidth",
            }:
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
            reason = (
                "deadline"
                if time.time() >= deadline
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
                        scope="Identified Cycle 5 module PIDs; sampled RSS, not a continuous cgroup peak",
                    ),
                )
        time.sleep(20)
    save(
        root / "deadline-enforcement.json",
        dict(
            start=started,
            stops=stops,
            scope="Identified Cycle 5 module PIDs; sampled RSS, not a continuous cgroup peak",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
