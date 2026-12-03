"""Run label-blind/development selection once prerequisite cache jobs finish."""

import json
import os
import time
from pathlib import Path

from .cycle7_resources import run


def wait(root, names):
    while True:
        jobs = [root / "jobs" / (name + ".json") for name in names]
        if all(p.exists() for p in jobs):
            values = [json.loads(p.read_text()) for p in jobs]
            if all(v["status"] != "RUNNING" for v in values):
                if any(v["status"] != "COMPLETED" for v in values):
                    raise RuntimeError("Selection prerequisite failed: " + str(names))
                return
        time.sleep(5)


def main():
    root = Path(".semantic/cycle-7")
    python = ".venv-semantic/bin/python"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    def job(name, module, *args):
        run(
            root,
            name,
            [python, "-m", "experiments.semantic." + module, *args],
            False,
            14400,
        )

    wait(root, ["native-qwen", "native-bge", "native-mixedbread"])
    job("conditioning-development", "cycle7_evaluate", "grid")
    job("conditioning-selected-fits", "cycle7_alignment", "selected")
    wait(
        root,
        [
            "learned-map-fits",
            "matched-supervision-controls",
            "matched-tuning-map-controls",
            "matched-tuning-native-controls",
        ],
    )
    job("alignment-development", "cycle7_evaluate", "selection")
    job("expansion-admission", "cycle7_expansion")
    job("expansion-fits", "cycle7_alignment", "expansion")
    job("alignment-development-expanded", "cycle7_evaluate", "selection")
    wait(root, ["shared-anchor-fits"])
    job("joint-development", "cycle7_joint", "selection")
    job("width-development", "cycle7_width", "selection")
    job("numerical-diagnostics", "cycle7_numerical")
    wait(root, ["candidate-0-full", "candidate-1-full"])
    job("primary-features", "cycle7_primary", "features")
    job("primary-selection-calibration", "cycle7_primary", "selection")
    job("anytime-selection", "cycle7_anytime", "select")


if __name__ == "__main__":
    main()
