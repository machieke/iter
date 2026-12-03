"""Bounded numerical stages wait for exact complete extraction and fitting jobs."""

import json
import time
from pathlib import Path

from .cycle8_resources import run


def main():
    root = Path(".semantic/cycle-8")

    def wait_for(names):
        while True:
            states = []
            for name in names:
                path = root / "jobs" / (name + ".json")
                states.append(
                    json.loads(path.read_text())["status"]
                    if path.exists()
                    else "PENDING"
                )
            if all(s == "COMPLETED" for s in states):
                return
            if any(s not in {"RUNNING", "PENDING", "COMPLETED"} for s in states):
                raise RuntimeError(
                    "Prerequisite failed: " + str(dict(zip(names, states)))
                )
            if (
                time.time()
                > json.loads((root / "numerical-tier.json").read_text())[
                    "deadline_epoch"
                ]
                - 600
            ):
                raise TimeoutError("Numerical window exhausted")
            time.sleep(5)

    def job(name, module, *args):
        path = root / "jobs" / (name + ".json")
        if not path.exists():
            run(
                root,
                name,
                [".venv-semantic/bin/python", "-m", module, *args],
                False,
                18000,
            )
        if json.loads(path.read_text())["status"] != "COMPLETED":
            raise RuntimeError("Immutable failed stage: " + name)

    wait_for(["native-full-2", "student-factorial"])
    job(
        "retrieval-development-selection",
        "experiments.semantic.cycle8_evaluate",
        "selection",
    )
    job("calibration-selection", "experiments.semantic.cycle8_calibration", "selection")
    job(
        "width-router-selection-retry-1",
        "experiments.semantic.cycle8_width",
        "selection",
    )
    job("encoder-router-selection", "experiments.semantic.cycle8_router", "selection")
    job(
        "resident-index-benchmark", "experiments.semantic.cycle8_benchmark", "benchmark"
    )
    wait_for(["multiwoz-parser-full"])
    job("dialogue-selection", "experiments.semantic.cycle8_dialogue", "selection")


if __name__ == "__main__":
    main()
