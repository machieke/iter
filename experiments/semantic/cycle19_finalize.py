"""Post-execution accounting only; never runs or changes frozen experiments."""

import argparse
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from .cycle19_common import ROOT, PUBLIC, assert_frozen
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle8_resources import start_stamp


def suite_summary():
    receipt = json.loads((ROOT / "jobs/fresh-full-suite.json").read_text())
    path = ROOT / "fresh-suite.xml"
    totals = dict(tests=0, failures=0, errors=0, skipped=0, seconds=0.0)
    if path.exists():
        tree = ET.parse(path)
        for suite in tree.getroot().iter("testsuite"):
            for key in ["tests", "failures", "errors", "skipped"]:
                totals[key] += int(suite.get(key, 0))
            totals["seconds"] += float(suite.get("time", 0))
    totals["passed"] = totals["tests"] - sum(
        totals[k] for k in ["failures", "errors", "skipped"]
    )
    result = dict(
        totals,
        status="PASS"
        if receipt["status"] == "COMPLETED"
        and totals["tests"] > 0
        and totals["failures"] == totals["errors"] == 0
        else "FAIL",
        checkout_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "fresh", text=True
        ).strip(),
        junit_sha256=sha(path) if path.exists() else None,
        supervisor=receipt,
        installation="Fresh detached source checkout; reused pinned installed assets",
    )
    save(ROOT / "fresh-suite-summary.json", result)
    return result


def cleanup():
    own = os.getpid()
    pids = set()
    active_jobs = []
    for path in (ROOT / "jobs").glob("*.json"):
        if path.name.endswith(".lease.json"):
            continue
        row = json.loads(path.read_text())
        if row.get("pid"):
            pids.add(row["pid"])
        if row.get("status") == "RUNNING":
            active_jobs.append(path.stem)
    for path in (ROOT / "jobs").glob("*.observations.jsonl"):
        for line in path.read_text().splitlines():
            pids.update(json.loads(line).get("owned_pids", []))
    alive, zombies = [], []
    for pid in sorted(pids - {own}):
        path = Path(f"/proc/{pid}/stat")
        try:
            state = path.read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        (zombies if state == "Z" else alive).append(
            dict(pid=pid, state=state, start_stamp=start_stamp(pid))
        )
    stat = os.statvfs(ROOT)
    result = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        clean=not active_jobs and not alive,
        registered_jobs_still_running=active_jobs,
        observed_owned_pids_still_live=alive,
        observed_owned_zombies=zombies,
        allocated_artifact_bytes=int(
            subprocess.check_output(["du", "-s", "-B1", str(ROOT.resolve())]).split()[0]
        ),
        free_bytes=stat.f_bavail * stat.f_frsize,
        deletion="No evidence deleted. Detached checkouts and all failed attempts retained.",
        scope="Sampled registered process trees; unrelated host processes were not touched. Reused PID candidates require manual identity review.",
    )
    save(ROOT / "cleanup.json", result)
    return result


def manifest():
    started = time.monotonic()
    assert_frozen()
    target = PUBLIC / "cycle-19-artifacts.json"
    public = {}
    private = {}
    for path in sorted(PUBLIC.glob("cycle-19-*")):
        if path.is_file() and path != target:
            public[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
    for path in [
        Path("experiments/semantic/cycle19_report.py"),
        Path("experiments/semantic/cycle19_finalize.py"),
        Path("README.md"),
    ]:
        public[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
    for path in sorted(ROOT.resolve().rglob("*")):
        relative = path.relative_to(ROOT.resolve())
        if (
            relative.parts[0] in {"R18", "fresh", "tmp"}
            or relative.as_posix() == "publication.json"
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        private[str(relative)] = dict(sha256=sha(path), bytes=path.stat().st_size)
    freeze = json.loads((ROOT / "freeze-receipt.json").read_text())
    result = dict(
        evaluation_freeze=freeze,
        public=public,
        private=private,
        excluded="Manifest itself; detached source checkouts and temporary test directories; symlink targets; private post-push publication.json. Frozen source/build locks identify checkout bytes separately.",
        privacy="Only hashes and sizes of private journals, vectors, licensed inputs and raw receipts are published; contents remain local.",
        generation_seconds=time.monotonic() - started,
    )
    save(target, result)
    return dict(public_files=len(public), private_files=len(private))


def refresh():
    """Refresh closed supervisor receipts after the supervised reducer exits."""
    from .cycle19_report import read, resources, write_reports

    assert_frozen()
    res = resources()
    assert all(r["status"] != "RUNNING" for r in res["jobs"].values())
    gates = read(PUBLIC / "cycle-19-gates.json")
    verified = bool(
        read(PUBLIC / "cycle-19-publication.json", {}).get("verified")
        and read(ROOT / "cleanup.json", {}).get("clean")
        and not res["unhealthy_samples"]
    )
    gates["gates"]["G10"]["status"] = "PASS" if verified else "PENDING_PUBLICATION"
    runtime = all(
        gates["gates"][g]["status"] == "PASS"
        for g in ["G2", "G3", "G4", "G7", "G8", "G10"]
    )
    semantic = runtime and all(
        gates["gates"][g]["status"] == "PASS" for g in ["G1", "G5", "G6"]
    )
    gates.update(
        research_runtime_qualified=runtime,
        research_semantics_qualified=semantic,
        selected_research_runtime="R19" if runtime else "R17/R2",
    )
    save(PUBLIC / "cycle-19-resources.json", res)
    save(PUBLIC / "cycle-19-gates.json", gates)
    write_reports(
        read(PUBLIC / "cycle-19-main-results.json"),
        read(PUBLIC / "cycle-19-cohort-results.json"),
        read(PUBLIC / "cycle-19-components.json"),
        gates["gates"],
        runtime,
        semantic,
        res,
        read(PUBLIC / "cycle-19-validation.json"),
    )
    return dict(
        job_status_counts=res["status_counts"],
        publication_gate=gates["gates"]["G10"]["status"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["suite", "cleanup", "manifest", "refresh"])
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "suite": suite_summary,
                "cleanup": cleanup,
                "manifest": manifest,
                "refresh": refresh,
            }[args.mode]()
        )
    )
