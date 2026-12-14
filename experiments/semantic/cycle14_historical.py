"""Exact historical component controls in the original frozen source checkout."""

import argparse
import json
import subprocess
from pathlib import Path
from .cycle4_corpus import save
from .cycle14_runtime import REPO


def run(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    old = Path("/tmp/iter-cycle13-verify-cfe32f0")
    revision = subprocess.check_output(
        ["git", "-C", str(old), "rev-parse", "HEAD"], text=True
    ).strip()
    assert revision == "cfe32f08e416c0a25f2dcbb25f991e5605c3c864"
    assert not subprocess.check_output(
        ["git", "-C", str(old), "status", "--porcelain"], text=True
    ).strip()
    py = str(REPO / ".venv-semantic/bin/python")
    commands = {
        "selector": [
            "cycle13_selection",
            "--cache",
            ".semantic/cycle-13/neural-final",
            "--fits",
            ".semantic/cycle-13/selector-fits",
        ],
        "identity": [
            "cycle13_identity",
            "--cache",
            ".semantic/cycle-13/neural-final",
            "--learned",
            ".semantic/cycle-13/learned-final",
        ],
        "relations": [
            "cycle13_relations",
            "--cache",
            ".semantic/cycle-13/neighborhoods-final",
            "--fits",
            ".semantic/cycle-13/relation-fits",
        ],
        "roles": ["cycle13_roles"],
    }
    records = []
    for key, parts in commands.items():
        command = [
            py,
            "-m",
            "experiments.semantic." + parts[0],
            *parts[1:],
            "--split",
            "final",
            "--output",
            str(out / key),
        ]
        subprocess.run(command, cwd=old, check=True)
        actual = json.loads((out / key / "results.json").read_text())["summary"]
        expected = json.loads(
            (REPO / ".semantic/cycle-13" / f"{key}-final/results.json").read_text()
        )["summary"]

        def deterministic(value):
            if isinstance(value, dict):
                return {k: deterministic(v) for k, v in value.items() if k != "seconds"}
            if isinstance(value, list):
                return [deterministic(v) for v in value]
            return value

        assert deterministic(actual) == deterministic(expected), key
        records.append(
            dict(
                component=key,
                exact_summary=True,
                excluded_operational_fields=["seconds"],
                revision=revision,
            )
        )
        print(json.dumps(records[-1]), flush=True)
    save(
        out / "results.json",
        dict(
            status="PASS",
            records=records,
            scope="Original frozen revision with reused compatible caches, same exposed cohorts and exact aggregate component scores; separate from Cycle14 integrated reference.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.output)
