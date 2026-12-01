"""Wait for exact cached prerequisites, then fit/lock development artifacts only."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle5_extract import deadline
from .cycle5_resources import processes


def run(root):
    root = Path(root)
    seen = None
    while True:
        running = processes()
        rss = sum(p["rss_kib"] for p in running) * 1024
        end = deadline(root, 0)
        active = any(p["module"].endswith("cycle5_extract") for p in running)
        markers = sorted(
            p.name
            for pattern in ("full-*-n*.json", "seed0-*-n*.json")
            for p in root.glob(pattern)
        )
        finished = all((root / f"full-{m}-n50000.json").exists() for m in range(3)) or (
            time.time() >= end and not active
        )
        if rss <= 40 * 1024**3:
            for model in range(3):
                for module, output, size in [
                    ("cycle5_calibrate", f"calibration-{model}.json", 1000),
                    ("cycle5_prototypes", f"prototype-lock-{model}.json", 5000),
                ]:
                    if (
                        any(
                            (root / f"{prefix}-{model}-n{size}.json").exists()
                            for prefix in ("full", "seed0")
                        )
                        and not (root / output).exists()
                    ):
                        with (root / f"scheduled-{module}-{model}.log").open(
                            "a"
                        ) as log:
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "experiments.semantic." + module,
                                    "--root",
                                    str(root),
                                    "--model",
                                    str(model),
                                ],
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=True,
                            )
            if seen != markers and ((root / "full-1-n50000.json").exists() or finished):
                with (root / "scheduled-fits.log").open("a") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiments.semantic.cycle5_fit",
                            "--root",
                            str(root),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                seen = markers
                save(
                    root / "development-scheduler.json",
                    dict(markers=markers, finished=finished, final_labels_opened=False),
                )
            if finished:
                return
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
