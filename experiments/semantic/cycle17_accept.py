"""Fixed acceptance scheduler. A failed cell is retained, never retried here."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .cycle17_common import ROOT, PUBLIC, assert_frozen
from .cycle4_corpus import save
from .cycle8_corpus import sha


def execute(name, command, cwd=None, inference=True, timeout=1800):
    root = ROOT.resolve()
    repo = Path.cwd()
    cmd = [
        sys.executable,
        "-m",
        "experiments.semantic.cycle16_supervise",
        "--root",
        str(root),
        "--name",
        name,
        "--timeout",
        str(timeout),
        "--cwd",
        str(cwd or repo),
    ]
    if inference:
        cmd.append("--inference")
    cmd.extend(["--", sys.executable, *command])
    return subprocess.run(cmd, cwd=repo).returncode


def build_check(arm):
    lock = json.loads((PUBLIC / f"cycle-17-{arm}-build.json").read_text())
    folder = ROOT / ("B" if arm == "B" else "R2")
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=folder, text=True
    ).strip()
    assert actual == lock["revision"], (arm, actual, lock["revision"])
    for path, expected in lock["source_hashes"].items():
        assert sha(folder / path) == expected, (arm, path)
    return folder.resolve(), lock


def main():
    lock = assert_frozen()
    root = ROOT.resolve()
    save(
        root / "acceptance-lock-receipt.json",
        dict(
            selection_sha256=sha(PUBLIC / "cycle-17-selection.json"),
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )
    # The common harness is outside the runtime manifests, copied identically.
    for arm in ["B", "R"]:
        folder, _ = build_check(arm)
        for path, expected in lock["harness_hashes"].items():
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            assert sha(target) == expected
    for split in ["regression"]:
        execute(
            "acceptance-components",
            [
                "-m",
                "experiments.semantic.cycle17_components",
                "--output",
                str(root / "acceptance-components"),
                "--split",
                split,
            ],
            timeout=2400,
        )
    for profile in ["R", "S"]:
        execute(
            f"acceptance-{profile}-worker",
            [
                "-m",
                "experiments.semantic.cycle17_worker",
                "--output",
                str(root / f"acceptance-{profile}-worker"),
                "--profile",
                profile,
                "--phase",
                "acceptance",
            ],
            timeout=1800,
        )
        execute(
            f"acceptance-{profile}-legacy",
            [
                "-m",
                "experiments.semantic.cycle17_worker",
                "--output",
                str(root / f"acceptance-{profile}-legacy"),
                "--profile",
                profile,
                "--phase",
                "legacy",
            ],
            timeout=1800,
        )
    for cell in lock["main_schedule"]:
        assert_frozen()
        name = cell["name"]
        arm = cell["arm"]
        folder = Path.cwd()
        valid = dict(
            valid=True,
            arm=arm,
            scenario=cell["scenario"],
            cache="Fresh process/local configured views; OS page cache uncontrolled",
            cpu_affinity=sorted(os.sched_getaffinity(0))[-4:],
            load_processes=2,
            assets=lock["asset_profile_lock"],
        )
        if arm in ["B", "R"]:
            folder, build = build_check(arm)
            valid["build"] = build["revision"]
            for path, h in lock["harness_hashes"].items():
                assert sha(folder / path) == h
        save(root / (name + "-validity.json"), valid)
        cmd = [
            "-m",
            "experiments.semantic.cycle17_agent",
            "--root",
            str(root / name),
            "--profile",
            arm,
            "--scenario",
            cell["scenario"],
        ]
        if cell.get("warm"):
            cmd.append("--warm")
        execute(name, cmd, cwd=folder, timeout=330)
        if arm in ["B", "R"]:
            build_check(arm)
    for mode, profile in [
        ("revisions", "S"),
        ("faults", "R"),
        ("faults", "S"),
        ("parity", "R"),
        ("parity", "S"),
        ("neural", "S"),
        ("assets", "S"),
        ("controls", "S"),
    ]:
        name = f"verification-{profile}-{mode}"
        execute(
            name,
            [
                "-m",
                "experiments.semantic.cycle17_verify",
                "--output",
                str(root / name),
                "--mode",
                mode,
                "--profile",
                profile,
            ],
            inference=mode not in {"assets", "controls"},
            timeout=600,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.parse_args()
    main()
