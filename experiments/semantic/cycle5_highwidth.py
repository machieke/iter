"""Schedule 4096D visibility only after 2560D releases memory, without resetting time."""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .cycle4_corpus import save
from .cycle5_extract import deadline
from .cycle5_resources import processes


def run(root, old_root):
    root = Path(root)
    old_root = Path(old_root)
    end = deadline(root, 4)
    asset = root / "models/4/asset-lock.json"
    started = datetime.now().isoformat()
    while time.time() < end:
        running = processes()
        rss = sum(p["rss_kib"] for p in running) * 1024
        active2560 = any(p["model"] == 3 for p in running)
        if asset.exists() and not active2560 and rss <= 12 * 1024**3:
            target = old_root / "models/4"
            if target.exists() and target.resolve() != (root / "models/4").resolve():
                raise ValueError("Refuse to replace another model asset directory")
            if not target.exists():
                target.symlink_to(
                    (root / "models/4").resolve(), target_is_directory=True
                )
            save(
                root / "highwidth-4096-schedule.json",
                dict(
                    status="STARTED",
                    waiting_since=started,
                    started=datetime.now().isoformat(),
                    prior_rss_bytes=rss,
                    memory_rule="Wait for 2560D exit and <=12GiB sampled existing experiment RSS; unchanged 48GiB aggregate monitor remains active",
                    model_assets=str((root / "models/4").resolve()),
                    deadline=end,
                ),
            )
            with (root / "visibility-4.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "experiments.semantic.cycle5_visibility",
                        "--root",
                        str(root),
                        "--old-root",
                        str(old_root),
                        "--model",
                        "4",
                        "--batch-size",
                        "2",
                        "--modes",
                        "final-token",
                        "marked-context",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            save(
                root / "highwidth-4096-exit.json",
                dict(
                    returncode=result.returncode,
                    deadline=end,
                    finished=datetime.now().isoformat(),
                ),
            )
            return
        time.sleep(20)
    save(
        root / "highwidth-4096-schedule.json",
        dict(
            status="BLOCKED_RESOURCE",
            waiting_since=started,
            reason="Fixed high-width deadline before verified weights and memory eligibility",
            deadline=end,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, default=4)
    a = p.parse_args()
    run(a.root, a.old_root)
