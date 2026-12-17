"""Fixed acceptance and integrity packages; preserve each original attempt."""

import argparse
from .cycle18_common import ROOT, assert_frozen
from .cycle18_accept import execute, verify_r17


WORKERS = [
    ("acceptance-development-S17", "S17", "development"),
    ("acceptance-new-S17", "S17", "acceptance"),
    ("acceptance-new-S18", "S18", "acceptance"),
    ("acceptance-exposed-development-S17", "S17", "exposed-development"),
    ("acceptance-exposed-variants-S17", "S17", "exposed-variants"),
    ("acceptance-legacy-R17", "R17", "legacy"),
    ("acceptance-legacy-R18", "R18", "legacy"),
    ("acceptance-legacy-S17", "S17", "legacy"),
]
VERIFICATION = [
    ("verification-final-assets", "assets", "S18", False),
    ("verification-controls", "controls", "S18", False),
    ("verification-R18-faults", "faults", "R18", True),
    ("verification-S18-faults", "faults", "S18", True),
    ("verification-fresh-neural", "neural", "S18", True),
]


def run(phase):
    lock = assert_frozen()
    assert lock["worker_packages"] == [list(row) for row in WORKERS]
    assert lock["verification_packages"] == [list(row) for row in VERIFICATION]
    if phase == "workers":
        for name, arm, cohort in WORKERS:
            assert_frozen()
            old = arm == "R17"
            cwd = verify_r17(lock) if old else None
            names = []
            if cohort.startswith("exposed-"):
                import json
                from .cycle18_common import PUBLIC

                historical = json.loads(
                    (PUBLIC / "cycle-17-fixture-lock.json").read_text()
                )
                names = [
                    "--names",
                    ",".join(
                        c["name"] for c in historical[cohort.removeprefix("exposed-")]
                    ),
                ]
                cohort = "exposed"
            execute(
                name,
                [
                    "-m",
                    "experiments.semantic.cycle17_worker"
                    if old
                    else "experiments.semantic.cycle18_worker",
                    "--output",
                    str((ROOT / name).resolve()),
                    "--profile",
                    "R" if old else arm,
                    "--phase",
                    cohort,
                    *names,
                ],
                cwd=cwd,
                timeout=1800,
            )
        execute(
            "acceptance-components",
            [
                "-m",
                "experiments.semantic.cycle18_components",
                "--output",
                str((ROOT / "acceptance-components").resolve()),
                "--split",
                "regression",
                "--arms",
                "S17,S18",
            ],
            timeout=2400,
        )
    else:
        for name, mode, arm, inference in VERIFICATION:
            assert_frozen()
            execute(
                name,
                [
                    "-m",
                    "experiments.semantic.cycle18_verify",
                    "--output",
                    str((ROOT / name).resolve()),
                    "--mode",
                    mode,
                    "--profile",
                    arm,
                ],
                timeout=600,
                inference=inference,
                verification=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["workers", "verification"], required=True)
    run(parser.parse_args().phase)
