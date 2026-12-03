"""Serialize complete candidate controls and independent-family visibility pilots."""

import json
import os
import time
from pathlib import Path

from .cycle7_resources import run


def main():
    root = Path(".semantic/cycle-7")
    while True:
        jobs = [
            json.loads((root / "jobs" / (n + ".json")).read_text())
            for n in ("native-qwen", "native-bge", "learned-generative-full")
        ]
        if all(j["status"] != "RUNNING" for j in jobs):
            if any(j["status"] != "COMPLETED" for j in jobs):
                raise RuntimeError("Native prerequisite failed")
            break
        time.sleep(5)
    python = ".venv-semantic/bin/python"
    for model, template in ((0, "meaning"), (1, "json")):
        for phase in ("selection", "full"):
            run(
                root,
                f"candidate-{model}-{phase}",
                [
                    python,
                    "-m",
                    "experiments.semantic.cycle7_extract",
                    "--kind",
                    "candidates",
                    "--model",
                    str(model),
                    "--template",
                    template,
                    "--phase",
                    phase,
                ],
                True,
                14400,
            )
    run(
        root,
        "bounded-live-actions",
        [python, "-m", "experiments.semantic.cycle7_live"],
        True,
        900,
    )
    os.environ["PYTHONPATH"] = str(root.absolute() / "runtime5") + ":" + str(Path.cwd())
    for model in ("qwen", "nemotron"):
        run(
            root,
            "highwidth-screen-" + model,
            [python, "-m", "experiments.semantic.cycle7_highwidth", "screen", model],
            True,
            3600,
        )
    for model in ("qwen", "nemotron"):
        run(
            root,
            "highwidth-pilot-" + model,
            [python, "-m", "experiments.semantic.cycle7_highwidth", "pilot", model],
            True,
            14400,
        )


if __name__ == "__main__":
    main()
