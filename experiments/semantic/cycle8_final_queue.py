"""Locked final evaluation in the original numerical resource window."""

import json
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_lock import verify_final_locks
from .cycle8_resources import run


def main():
    root = Path(".semantic/cycle-8")
    verify_final_locks(root)
    if not (root / "final-label-release.json").exists():
        raise ValueError("Committed final-label release required")
    for name in (
        "evaluate",
        "calibration",
        "width",
        "dialogue",
        "relations",
        "active",
        "router",
    ):
        job = "final-" + name
        path = root / "jobs" / (job + ".json")
        if not path.exists():
            run(
                root,
                job,
                [
                    ".venv-semantic/bin/python",
                    "-m",
                    "experiments.semantic.cycle8_" + name,
                    "final",
                ],
                False,
                14400,
            )
        if json.loads(path.read_text())["status"] != "COMPLETED":
            raise RuntimeError("Immutable failed final stage: " + name)
    save(root / "final-queue-complete.json", dict(completed_epoch=time.time()))


if __name__ == "__main__":
    main()
