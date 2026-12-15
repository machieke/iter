"""Locked sequential acceptance runs. No retries or additional main rehearsals."""

import json
import os
import subprocess
import sys
from .cycle16_common import ROOT, PUBLIC, source_hashes, assert_frozen
from .cycle4_corpus import save


def schedule():
    rows = []
    for repetition in range(1, 4):
        for scenario in ["ordinary", "correction"]:
            for profile in ["reference", "reference-composition"]:
                rows.append(
                    dict(
                        name=f"accept-main-{repetition}-{scenario}-{profile}",
                        profile=profile,
                        scenario=scenario,
                        warm=scenario == "correction",
                    )
                )
    for scenario in ["journey-shared", "journey-cursor"]:
        rows.append(
            dict(
                name="accept-" + scenario,
                profile="reference-composition",
                scenario=scenario,
                warm=False,
            )
        )
    return rows


def run():
    assert_frozen()
    lock = PUBLIC / "cycle-16-selection.json"
    assert subprocess.check_output(["git", "show", f"HEAD:{lock}"]) == lock.read_bytes()
    assert json.loads(lock.read_text())["source_hashes"] == source_hashes()
    results = []
    for row in schedule():
        command = [
            sys.executable,
            "-m",
            "experiments.semantic.cycle16_supervise",
            "--root",
            str(ROOT),
            "--name",
            row["name"],
            "--inference",
            "--timeout",
            "280",
            "--",
            sys.executable,
            "-m",
            "experiments.semantic.cycle16_agent",
            "--root",
            str(ROOT / row["name"]),
            "--profile",
            row["profile"],
            "--scenario",
            row["scenario"],
        ]
        if row["warm"]:
            command.append("--warm")
        result = subprocess.run(
            command, env=dict(os.environ, TMPDIR=str(ROOT.resolve() / "tmp"))
        )
        results.append(dict(row, supervisor_exit=result.returncode))
        save(ROOT / "acceptance-matrix-progress.json", results)
        print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    run()
