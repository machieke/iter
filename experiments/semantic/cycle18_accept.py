"""Frozen fourteen-run actual-main matrix; failed or missing cells are not rerun."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from .cycle18_common import ROOT, PUBLIC, assert_frozen
from .cycle4_corpus import save
from .cycle8_corpus import sha


def schedule():
    rows = []
    for pair in range(6):
        order = ["R17", "R18"] if pair in {0, 2, 4} else ["R18", "R17"]
        for arm in order:
            rows.append(
                dict(
                    name=f"acceptance-pair-{pair}-{arm}",
                    pair=pair,
                    arm=arm,
                    scenario="ordinary" if pair < 3 else "correction",
                    warm=pair >= 3,
                )
            )
    rows += [
        dict(
            name="acceptance-S18-" + scenario, arm="S18", scenario=scenario, warm=False
        )
        for scenario in ["journey-recovery", "journey-concurrent"]
    ]
    return rows


def execute(
    name, command, *, cwd=None, inference=True, timeout=1800, verification=False
):
    root = ROOT.resolve()
    # A scheduler restart may resume unattempted cells, but never retry a receipt.
    if (root / "jobs" / f"{name}.json").exists():
        return dict(skipped_existing=True, receipt=str(root / "jobs" / f"{name}.json"))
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
        str(cwd or Path.cwd()),
    ]
    if inference:
        cmd.append("--inference")
    if verification:
        cmd.append("--verification")
    cmd += ["--", sys.executable, *command]
    return dict(exit_code=subprocess.run(cmd).returncode)


def verify_r17(lock):
    folder = (ROOT / "R17").resolve()
    build = json.loads((PUBLIC / "cycle-17-R-build.json").read_text())
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=folder, text=True
        ).strip()
        == build["revision"]
    )
    for path, digest in build["source_hashes"].items():
        assert sha(folder / path) == digest, path
    for path, digest in lock["R17_harness_hashes"].items():
        assert sha(folder / path) == digest, path
    assert (folder / ".semantic/cycle-17").resolve() == ROOT.resolve()
    return folder


def input_audit(folder, cell):
    import sqlite3

    lock = json.loads((PUBLIC / "cycle-18-query-lock.json").read_text())
    journey = cell["scenario"].startswith("journey-")
    stages = lock["journeys"][cell["scenario"]] if journey else []
    wanted = (
        [s["input"] for s in stages]
        if journey
        else lock["core_inputs"][cell["scenario"]]
    )
    direct = {s["input"]["message_id"] for s in stages if s.get("setup_only")}
    if cell.get("warm"):
        wanted = [lock["warmup_input"], *wanted]
        direct.add(lock["warmup_input"]["message_id"])
    expected = {
        r["message_id"]: dict(
            r,
            provenance={
                **r.get("provenance", {}),
                **({} if r["message_id"] in direct else lock["channel_provenance"]),
            },
        )
        for r in wanted
    }
    database = folder / "queue.sqlite3"
    if not database.exists():
        return dict(matches=False, available=False)
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        actual = [
            json.loads(row[0])
            for row in connection.execute("SELECT payload FROM messages")
        ]
    matched = len({r["message_id"] for r in actual}) == len(actual) and all(
        r["message_id"] in expected
        and all(r.get(k, {}) == v for k, v in expected[r["message_id"]].items())
        for r in actual
    )
    return dict(
        matches=matched,
        available=True,
        expected_sources=len(expected),
        observed_sources=len(actual),
        subset_allowed_only_for_failed_attempt=True,
    )


def main():
    lock = assert_frozen()
    root = ROOT.resolve()
    assert lock["main_schedule"] == schedule()
    receipt = root / "acceptance-lock-receipt.json"
    if not receipt.exists():
        save(
            receipt,
            dict(
                selection_sha256=sha(PUBLIC / "cycle-18-selection.json"),
                revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            ),
        )
    for cell in lock["main_schedule"]:
        assert_frozen()
        active = [
            p.stem
            for p in (root / "jobs").glob("*.json")
            if not p.name.endswith(".lease.json")
            and (lambda j: j.get("status") == "RUNNING" and j.get("inference"))(
                json.loads(p.read_text())
            )
        ]
        assert not active, (
            "Unrelated inference would invalidate the main matrix",
            active,
        )
        old = cell["arm"] == "R17"
        folder = verify_r17(lock) if old else Path.cwd()
        name = cell["name"]
        if (root / "jobs" / f"{name}.json").exists():
            continue
        validity = dict(
            arm=cell["arm"],
            scenario=cell["scenario"],
            preregistered=True,
            attempted=False,
            valid=None,
            cache="Fresh process; shared pinned assets; OS caches and external host load uncontrolled",
            cpu_affinity=[4, 5, 6, 7],
            load_processes=2,
            build=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=folder, text=True
            ).strip(),
            profile_id=lock["profiles"][cell["arm"]]["id"],
            input_schedule_sha256=lock["query_lock_sha256"],
        )
        save(root / f"{name}-validity.json", validity)
        command = [
            "-m",
            "experiments.semantic.cycle17_agent"
            if old
            else "experiments.semantic.cycle18_agent",
            "--root",
            str(root / name),
            "--profile",
            "R" if old else cell["arm"],
            "--scenario",
            cell["scenario"],
        ]
        if cell.get("warm"):
            command.append("--warm")
        result = execute(name, command, cwd=folder, timeout=330)
        job_path = root / "jobs" / f"{name}.json"
        job = json.loads(job_path.read_text()) if job_path.exists() else {}
        result_path = root / name / "results.json"
        actual = json.loads(result_path.read_text()) if result_path.exists() else {}
        inputs = (
            input_audit(root / name, cell)
            if (root / name).exists()
            else dict(matches=False, available=False)
        )
        validity.update(
            result=result,
            attempted=bool(job.get("pid")),
            valid=bool(
                job.get("pid")
                and job.get("failure") is None
                and actual
                and actual.get("sources_unchanged")
                and actual.get("profile", {}).get("id") == validity["profile_id"]
                and actual.get("cpu_affinity") == validity["cpu_affinity"]
                and actual.get("load_processes") == 2
                and inputs["matches"]
                and (
                    actual.get("status") != "PASS"
                    or inputs["observed_sources"] == inputs["expected_sources"]
                )
            ),
            input_audit=inputs,
            receipt_available=bool(actual),
            resource_failure=job.get("failure"),
            resource_status=job.get("status"),
        )
        save(root / f"{name}-validity.json", validity)
        if old:
            verify_r17(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    main()
