"""Bounded post-extraction diagnostics and direct inference verification."""

import json
import time
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_resources import run


def main():
    root = Path(".semantic/cycle-8")

    def wait_path(path, neural=False):
        deadline = json.loads(
            (
                root / ("primary-tier.json" if neural else "numerical-tier.json")
            ).read_text()
        )["deadline_epoch"]
        while not path.exists():
            if time.time() > deadline - 600:
                raise TimeoutError("Original cumulative window exhausted while waiting")
            time.sleep(5)

    def job(name, module, *args, neural=False):
        path = root / "jobs" / (name + ".json")
        if not path.exists():
            run(
                root,
                name,
                [".venv-semantic/bin/python", "-m", module, *args],
                neural,
                14400,
            )
        if json.loads(path.read_text())["status"] != "COMPLETED":
            raise RuntimeError("Immutable failed stage: " + name)

    wait_path(root / "neural-queue-complete.json", True)
    wait_path(root / "primary-calibration.json", True)
    job("student-live-cost", "experiments.semantic.cycle8_live", neural=True)
    job(
        "worker-channel-verification",
        "experiments.semantic.cycle8_runtime",
        "--output",
        str(root / "runtime-verification"),
        neural=True,
    )
    job(
        "relation-factor-pln-selection",
        "experiments.semantic.cycle8_relations",
        "selection",
    )
    job("fresh-numerical-audit", "experiments.semantic.cycle8_numerical", "numerical")
    job("multi-view-memory-demo", "experiments.semantic.cycle8_numerical", "memory")
    save(root / "followup-queue-complete.json", dict(completed_epoch=time.time()))


if __name__ == "__main__":
    main()
