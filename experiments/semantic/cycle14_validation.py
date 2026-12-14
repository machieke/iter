"""Collect completed verification receipts without changing any evaluation gate."""

import re
import subprocess
from .cycle14_report import DOCS, FROZEN, ROOT, digest, public, read


def run():
    selection = read(DOCS / "cycle-14-selection.json")
    changed = [
        p for p, expected in selection["source_hashes"].items() if digest(p) != expected
    ]
    assert not changed, changed
    tests = []
    for name, count, revision in [
        ("baseline-suite", 347, selection["base"]),
        ("frozen-checkout-suite", 377, FROZEN),
        ("recovery-checkout-suite", 380, "3c9ba45a6b0158e565f69f2766cf796737f32cd5"),
    ]:
        job = read(ROOT / "jobs" / (name + ".json"))
        log = ROOT / "jobs" / (name + ".log")
        assert job["status"] == "COMPLETED" and job["exit_code"] == 0
        matches = re.findall(r"(\d+) passed.*?in ([\d.]+)s", log.read_text())
        assert matches and int(matches[-1][0]) == count
        tests.append(
            dict(
                job=name,
                checkout_revision=revision,
                passed=count,
                pytest_seconds=float(matches[-1][1]),
                supervisor_seconds=job["seconds"],
                log_sha256=digest(log),
            )
        )
    fresh_main = []
    for load in ["idle", "loaded"]:
        job = read(ROOT / "jobs" / ("fresh-main-" + load + ".json"))
        data = read(ROOT / ("fresh-main-" + load) / "results.json")
        assert job["status"] == "COMPLETED" and data["status"] == "PASS"
        assert job["revision"] == FROZEN
        assert data["cpus"] == [4, 5, 6, 7] and data["batch_budget_seconds"] == 240
        assert (
            data["tool_deadline_misses"] == 0
            and data["terminal_exact"]
            and data["restart_exact"]
        )
        fresh_main.append(dict(checkout_revision=FROZEN, result=data))
    numerical = read(ROOT / "fresh-numerical/numerical-results.json")
    neural = read(ROOT / "fresh-neural/results.json")
    assert numerical["status"] == neural["status"] == "PASS"
    annotation = read(DOCS / "cycle-14-annotation-status.json")
    public(
        "validation",
        dict(
            frozen_implementation_evaluation_revision=FROZEN,
            published_base=selection["base"],
            historical_component_revision=selection["historical_component_revision"],
            compatibility_repair_revision="58ac527803e23a166272e42fa19a01fd4f64bd90",
            operational_recovery_revisions=[
                "81756747b796dcf6a331aa838ffb1a806444825f",
                "3c9ba45a6b0158e565f69f2766cf796737f32cd5",
            ],
            reporting_source_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            frozen_hashes_verified=len(selection["source_hashes"]),
            changed_frozen_files=changed,
            tests=tests,
            fresh_actual_main=fresh_main,
            selected_numerical_refits_and_corpus_reconstruction=numerical,
            fresh_neural=neural,
            native_parity_receipts="cycle-14-runtime-parity.json",
            annotation=annotation,
            runtime_all_attempt_progress="FAIL_MONITOR_INTERRUPTION_AND_LOADED_BATCH_TIMEOUT",
            engineering_scope="Fresh detached source checkouts with reused Python environment, runtime/assets and compatible training features; not an independent installation. Additional source-level reports do not change frozen semantics. Actual main uses scripted local transport, not independent generative/task quality.",
            publication_verification="Publication commit is the commit containing this report. Compare local HEAD, fork Git ref and GitHub API; final receipt is private to avoid a self-referential commit hash.",
        ),
    )


if __name__ == "__main__":
    run()
