"""Only the two preregistered loaded runtime cells, three matched repeats."""

import json
import subprocess
import sys
import time
from pathlib import Path
from perception.integrated_profile import load_profile
from .cycle15_runtime import configuration
from .cycle15_common import ROOT, PUBLIC
from .cycle4_corpus import save


def run():
    selection = json.loads((PUBLIC / "cycle-15-selection.json").read_text())
    profiles = {
        "reference": (PUBLIC / "cycle-15-baseline-profile.json").resolve(),
        "selected": Path(selection["selected_profile"]),
    }
    ids = {
        name: load_profile(configuration(ROOT, profile))["id"]
        for name, profile in profiles.items()
    }
    deduplicated = ids["reference"] == ids["selected"]
    if deduplicated:
        profiles.pop("selected")
    output = ROOT / "runtime"
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        profiles={k: str(v) for k, v in profiles.items()},
        profile_ids=ids,
        deduplicated=deduplicated,
        repetitions=3,
        cells=["ordinary", "warm-correction"],
        per_cell_batch_seconds=240,
        planned_trials=6 * len(profiles),
        forecast_upper_seconds=280 * 6 * len(profiles),
        forecast_peak_rss_bytes=4 * 1024**3,
        load_processes=2,
        load_cpus=[4, 5, 6, 7],
        tool_deadline=5,
    )
    save(output / "manifest.json", manifest)
    attempts = []
    for repetition in range(3):
        for scenario in ["ordinary", "correction"]:
            for name, profile in profiles.items():
                cell = f"{name[:3]}-{scenario}-{repetition}"
                destination = output / cell
                command = [
                    sys.executable,
                    "-m",
                    "experiments.semantic.cycle15_supervise",
                    "--name",
                    "runtime-" + cell,
                    "--inference",
                    "--timeout",
                    "280",
                    "--",
                    "taskset",
                    "-c",
                    "4-7",
                    sys.executable,
                    "-m",
                    "experiments.semantic.cycle15_agent",
                    "--root",
                    str(destination),
                    "--load",
                    "loaded",
                    "--scenario",
                    scenario,
                    "--profile",
                    str(profile),
                ]
                if scenario == "correction":
                    command.append("--warm")
                start = time.monotonic()
                completed = subprocess.run(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                (output / (cell + ".supervisor.log")).write_text(completed.stdout)
                result = (
                    json.loads((destination / "results.json").read_text())
                    if (destination / "results.json").exists()
                    else dict(status="INCOMPLETE", missing_counters=True)
                )
                attempts.append(
                    dict(
                        cell=cell,
                        profile=name,
                        repetition=repetition,
                        scenario=scenario,
                        exit_code=completed.returncode,
                        wall_seconds=time.monotonic() - start,
                        result=result,
                    )
                )
                save(
                    output / "attempts.json",
                    dict(
                        manifest=manifest,
                        attempts=attempts,
                        remaining=manifest["planned_trials"] - len(attempts),
                    ),
                )
                print(
                    json.dumps(
                        dict(
                            cell=cell,
                            status=result["status"],
                            exit_code=completed.returncode,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run()
