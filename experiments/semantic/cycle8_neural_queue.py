"""Serialize independently admitted Cycle 8 neural jobs after native extraction."""

import json
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_resources import run


def main():
    root = Path(".semantic/cycle-8")
    while True:
        path = root / "jobs/native-full-2.json"
        if path.exists():
            state = json.loads(path.read_text())["status"]
            if state == "COMPLETED":
                break
            if state != "RUNNING":
                raise RuntimeError(
                    "Native queue failed; preserve attempt before resuming"
                )
        if (
            time.time()
            > json.loads((root / "primary-tier.json").read_text())["deadline_epoch"]
            - 600
        ):
            raise TimeoutError(
                "Neural window expired while waiting for serialized predecessor"
            )
        time.sleep(5)

    def job(name, module, *args):
        existing = root / "jobs" / (name + ".json")
        if existing.exists():
            receipt = json.loads(existing.read_text())
            if receipt["status"] == "COMPLETED":
                return receipt
            if receipt["status"] == "RUNNING":
                raise RuntimeError(
                    "Previous supervisor still registered running: " + name
                )
            name = name + "-retry-1"
            existing = root / "jobs" / (name + ".json")
            if existing.exists():
                receipt = json.loads(existing.read_text())
                if receipt["status"] == "COMPLETED":
                    return receipt
                raise RuntimeError("Preserve repeated failed attempt: " + name)
        run(root, name, [".venv-semantic/bin/python", "-m", module, *args], True, 18000)
        result = json.loads(existing.read_text())
        if result["status"] != "COMPLETED":
            raise RuntimeError("Failed neural stage: " + name)
        return result

    job(
        "multiwoz-parser-pilot",
        "experiments.semantic.cycle8_dialogue",
        "parser",
        "--pilot",
    )
    job("multiwoz-parser-full", "experiments.semantic.cycle8_dialogue", "parser")
    for arm in ("parser", "coref", "constrained", "unconstrained"):
        job(
            "relation-" + arm + "-pilot",
            "experiments.semantic.cycle8_observations",
            arm,
            "pilot",
        )
    estimates = {
        arm: json.loads((root / ("relations-" + arm) / "pilot.json").read_text())[
            "mean_seconds"
        ]
        * 384
        * 1.5
        + 120
        for arm in ("parser", "coref", "constrained", "unconstrained")
    }
    available = (
        json.loads((root / "primary-tier.json").read_text())["deadline_epoch"]
        - time.time()
        - 600
        - 1200
    )
    selected = []
    # Bounded candidate classification is the decision-relevant primary arm.
    remaining = available
    for arm in ("constrained", "parser", "coref", "unconstrained"):
        if estimates[arm] < remaining:
            selected.append(arm)
            remaining -= estimates[arm]
        else:
            save(
                root / ("relations-" + arm) / "admission.json",
                dict(
                    status="RESOURCE_BLOCKED",
                    reason="Complete joint cohort forecast exceeds remaining cumulative neural window plus fresh-inference reserve",
                    forecast_seconds=estimates[arm],
                    available_seconds=remaining,
                ),
            )
    save(
        root / "relation-joint-admission.json",
        dict(
            estimates=estimates,
            available_seconds=available,
            reserved_fresh_inference_seconds=1200,
            selected=selected,
            whole_population=384,
        ),
    )
    for arm in selected:
        job(
            "relation-" + arm + "-full",
            "experiments.semantic.cycle8_observations",
            arm,
            "full",
        )
    save(
        root / "neural-queue-complete.json",
        dict(completed_epoch=time.time(), selected=selected),
    )


if __name__ == "__main__":
    main()
