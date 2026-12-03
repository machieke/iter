"""Commit all global locks before releasing labels, then prepare review artifacts."""

import subprocess
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_data import read
from .cycle8_lock import freeze, release


def main():
    root = Path(".semantic/cycle-8")
    deadline = read("numerical-tier", root)["deadline_epoch"]
    while not (root / "followup-queue-complete.json").exists():
        if time.time() >= deadline - 600:
            raise TimeoutError(
                "Original numerical window exhausted before final release"
            )
        time.sleep(5)
    if (
        read("fresh-validation", root)["status"] != "PASS"
        or read("jobs/fresh-tests-integrity", root)["status"] != "COMPLETED"
    ):
        raise ValueError("Fresh validation must finish before label release")
    dirty = subprocess.check_output(
        ["git", "diff", "--name-only"], text=True
    ).splitlines()
    if any(not p.startswith("docs/semantic-perception/cycle-8-") for p in dirty):
        raise ValueError("Commit and review implementation before final release")
    if not (root / "selection-lock.json").exists():
        freeze(root)
    paths = [
        "docs/semantic-perception/cycle-8-" + name + ".json"
        for name in (
            "selection-lock",
            "calibration-lock",
            "evidence-file-lock",
            "student-live-cost",
        )
    ]
    subprocess.run(["git", "add", *paths], check=True)
    staged = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only"], text=True
    ).splitlines()
    if set(staged) - set(paths):
        raise ValueError("Unexpected staged changes before global-lock commit")
    if staged:
        subprocess.run(
            [
                "git",
                "commit",
                "-m",
                "Lock Cycle 8 selections, calibration and exact evidence before final labels",
            ],
            check=True,
        )
    release(root)
    subprocess.run(
        [".venv-semantic/bin/python", "-m", "experiments.semantic.cycle8_final_queue"],
        check=True,
    )
    for stage in ("resources", "validate", "cells"):
        subprocess.run(
            [
                ".venv-semantic/bin/python",
                "-m",
                "experiments.semantic.cycle8_publish",
                stage,
            ],
            check=True,
        )
    subprocess.run(
        [".venv-semantic/bin/python", "-m", "experiments.semantic.cycle8_report"],
        check=True,
    )
    subprocess.run(
        [".venv-semantic/bin/python", "-m", "experiments.semantic.cycle8_figures"],
        check=True,
    )
    for stage in ("audit", "manifest"):
        subprocess.run(
            [
                ".venv-semantic/bin/python",
                "-m",
                "experiments.semantic.cycle8_publish",
                stage,
            ],
            check=True,
        )
    save(
        root / "review-ready.json",
        dict(
            completed_epoch=time.time(),
            status="READY_FOR_ARTIFACT_REVIEW",
            final_commit_and_push_done=False,
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save(
            ".semantic/cycle-8/finish-queue-failure.json",
            dict(error=type(error).__name__ + ": " + str(error), epoch=time.time()),
        )
        raise
