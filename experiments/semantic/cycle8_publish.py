"""Exact Cycle 8 accounting and bounded, auditable publication artifacts."""

import argparse
import json
import platform
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_data import read
from .cycle8_plan import BASELINE

PUBLIC = Path("docs/semantic-perception")


def receipts(root):
    values = {}
    for path in sorted((root / "jobs").glob("*.json")):
        if not path.name.endswith(".lease.json"):
            value = json.loads(path.read_text())
            if "name" in value:
                for suffix, key in (
                    (".log", "log_sha256"),
                    (".samples.jsonl", "samples_sha256"),
                ):
                    artifact = path.with_name(value["name"] + suffix)
                    if artifact.exists():
                        value[key] = sha(artifact)
                values[value["name"]] = value
    return values


def resources(root):
    jobs = receipts(root)
    samples = dict(
        count=0,
        peak_aggregate_rss_bytes=0,
        peak_new_artifact_bytes=0,
        minimum_free_bytes=None,
        maximum_sample_gap_seconds=0.0,
        unhealthy_samples=0,
    )
    for path in sorted((root / "jobs").glob("*.samples.jsonl")):
        for line in path.open():
            value = json.loads(line)
            samples["count"] += 1
            samples["peak_aggregate_rss_bytes"] = max(
                samples["peak_aggregate_rss_bytes"], value["rss_bytes"]
            )
            samples["peak_new_artifact_bytes"] = max(
                samples["peak_new_artifact_bytes"], value["artifact_bytes"]
            )
            samples["minimum_free_bytes"] = (
                value["free_bytes"]
                if samples["minimum_free_bytes"] is None
                else min(samples["minimum_free_bytes"], value["free_bytes"])
            )
            samples["maximum_sample_gap_seconds"] = max(
                samples["maximum_sample_gap_seconds"], value["gap_seconds"]
            )
            samples["unhealthy_samples"] += not value["healthy"]
    tiers = {}
    for name in ("primary", "numerical"):
        tier = read(name + "-tier", root)
        eligible = [
            v for v in jobs.values() if name == "numerical" or v.get("inference")
        ]
        end = max(
            datetime.fromisoformat(v["completed_utc"]).timestamp()
            for v in eligible
            if "completed_utc" in v
        )
        tiers[name] = dict(
            **tier,
            last_recorded_completion_epoch=end,
            elapsed_to_last_recorded_completion_seconds=end - tier["start_epoch"],
            completed_inside_absolute_deadline=end <= tier["deadline_epoch"]
        )
    report = dict(
        tiers=tiers,
        limits=read("resource-limits", root),
        samples=samples,
        job_status_counts=dict(Counter(v["status"] for v in jobs.values())),
        recorded_attempt_wall_seconds=sum(v.get("seconds", 0) for v in jobs.values()),
        missing_duration_receipts=[k for k, v in jobs.items() if "seconds" not in v],
        wall_sum_scope="Overlapping jobs and aggregate RSS samples are not independent; summed wall time is neither elapsed window nor CPU time",
        monetary_cost=dict(
            api_usd=0,
            paid_gpu_usd=0,
            local_cpu_cost=None,
            local_cpu_cost_scope="Unmetered; no invented dollar estimate",
        ),
        reuse="Existing pinned weights, all earlier caches and Python environment reused; symlink targets and installed dependencies excluded from Cycle 8 new-artifact meter",
        dependency_versions={
            d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]
        },
        python=platform.python_version(),
        supervisor_incident=read("orphaned-supervisor-audit", root),
        supervision_scope="Recorded samples satisfy reported bounds only over observed intervals. One supervisor termination has an unobserved gap; child stopped on stale lease and failed attempt is retained.",
        jobs=jobs,
    )
    save(PUBLIC / "cycle-8-resource-report.json", report)
    save(root / "resource-report.json", report)
    failures = dict(
        job_failures={k: v for k, v in jobs.items() if v["status"] != "COMPLETED"},
        orchestration_incidents=[
            dict(
                stage="initial numerical orchestration",
                error="Caller treated cycle8_resources.run return None as a receipt after successful multiwoz-conservative completion",
                consequence="Queue stopped; completed receipt retained and later queue reads receipt file",
                research_output_changed=False,
            ),
            dict(
                stage="width-router-selection",
                error="Frozen readout registry path incorrectly pointed at Cycle 8",
                consequence="Failed receipt retained; explicit corrected retry reused unchanged Cycle 7 geometry",
            ),
            dict(
                stage="relation-constrained-pilot",
                error="Outer supervisor exited 143; cause not established",
                consequence="Child stopped on stale lease; original partial cache and failed receipt retained; explicit retry completed",
            ),
            dict(
                stage="final-relations",
                error="NumPy boolean in known-relation macro interval was not JSON serializable",
                consequence="Original failed receipt, log and partial 12-cell report retained; explicit retry converts only the report adequacy flag to a Python boolean, reusing exact validated PLN caches",
                selections_or_evidence_changed=False,
                preserved_partial_report=".semantic/cycle-8/failed-attempts/final-relations/relational-results.json",
            ),
            dict(
                stage="final-relations-retry-1",
                error="Completed all 24 graph diagnostics; extraction summary treated a successful record's null error as text",
                consequence="Failed receipt and completed graph outputs retained; final-extraction-retry-1 resumes only extraction reporting with null errors treated as absent",
                selections_or_evidence_changed=False,
            ),
        ],
        research_failures_are_separate=True,
    )
    if (root / "extraction-results.json").exists():
        failures["extraction_invalid_or_missing_documents"] = {
            k: {
                field: v["counts"].get(field, 0)
                for field in ("documents", "invalid_abstain", "missing_outputs")
            }
            for k, v in read("extraction-results", root)["cells"].items()
        }
    save(PUBLIC / "cycle-8-failure-census.json", failures)
    return report


def validate(root):
    fresh = read("fresh-validation", root)
    if fresh["status"] != "PASS":
        raise ValueError("Fresh checkout validation did not pass")
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", BASELINE, "HEAD"], text=True
    ).splitlines()
    previous = [
        name
        for name in changed
        if name.startswith("docs/semantic-perception/cycle-")
        and not name.startswith("docs/semantic-perception/cycle-8-")
    ]
    allowed_code = {
        "perception/concept_memory.py",
        "perception/metric_learning.py",
        "perception/paired_checkpoint.py",
        "perception/constrained_observations.py",
        "tests/test_semantic_cycle8.py",
        "iter-cycle-8-codex-instructions.md",
    }
    unexpected = [
        name
        for name in changed
        if not (
            name.startswith("docs/semantic-perception/cycle-8-")
            or name.startswith("experiments/semantic/cycle8_")
            or name in allowed_code
        )
    ]
    if previous or unexpected:
        raise ValueError(
            "Prior artifacts or defaults changed: " + str(previous + unexpected)
        )
    live = read("student-live-cost", root)
    runtime = read("worker-results", root / "runtime-verification")
    final_test_name = "fresh-tests-final-reporting"
    final_tests = receipts(root)[final_test_name]
    if final_tests["status"] != "COMPLETED":
        raise ValueError("Final implementation suite did not complete")
    test_match = re.search(
        r"(\d+) passed in ([\d.]+)s",
        (root / "jobs" / (final_test_name + ".log")).read_text(),
    )
    if test_match is None:
        raise ValueError("Final implementation test count missing")
    checkout = read(final_test_name + "-checkout", root)
    if subprocess.check_output(
        ["git", "-C", checkout["checkout"], "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("Final test checkout changed")
    refit_paths = [
        "experiments/semantic/cycle8_" + name + ".py"
        for name in ("reproduce", "metric", "student", "corpus", "aux_corpus", "data")
    ]
    refit_changes = subprocess.check_output(
        ["git", "diff", "--name-only", fresh["revision"], "HEAD", "--", *refit_paths],
        text=True,
    ).splitlines()
    if refit_changes:
        raise ValueError("Verified fit/corpus implementation changed")
    result = dict(
        status="PASS",
        fresh_checkout=fresh,
        final_source_tests=dict(
            receipt=final_tests,
            checkout=checkout,
            source_tree_clean_after=True,
            passed=int(test_match[1]),
            seconds=float(test_match[2]),
        ),
        refit_corpus_code_changes_since_verification=refit_changes,
        cached_refits=read("fresh-refits", root),
        corpus_reconstruction=read("fresh-corpus", root),
        fresh_inference=live["fresh_inference"],
        cache_results_reused=False,
        reused_dependencies_weights_and_source_archives=True,
        independent_replication_claimed=False,
        worker_channel=runtime,
        pln_cycle_regression=read("pln-cycle-regression-results", root),
        memory_contract=read("memory-contract-results", root),
        leakage=read("leakage-audit", root)["status"],
        preserved_earlier_reports=not previous,
        defaults_unchanged=not unexpected,
        changed_paths=changed,
        final_release=read("final-label-release", root),
        numerical_parity_scope="Strict FP32 full-ranking gate reported independently; its research failure does not invalidate FP64 reference execution",
    )
    save(PUBLIC / "cycle-8-validation.json", result)
    for source, target in (
        ("fresh-refits", "cached-refits"),
        ("fresh-corpus", "corpus-reconstruction"),
    ):
        save(PUBLIC / ("cycle-8-" + target + ".json"), read(source, root))
    save(PUBLIC / "cycle-8-worker-channel.json", runtime)
    return result


def cell_registry(root):
    plan = read("plan", root)
    metrics = read("final-metrics", root)
    width = read("width-results", root)
    index = read("resident-index-results", root)
    extraction = read("extraction-results", root)
    graphs = read("relational-results", root)
    dialogue = read("dialogue-results", root)
    active = read("active-results", root)
    calibration = read("calibration-results", root)
    cells = []
    for original in plan["cells"]:
        cell = dict(original)
        name, package = cell["id"], cell["package"]
        cell["status"] = "COMPLETED"
        cell["scope"] = "Executed planned record; research gate evaluated separately"
        if name.startswith("preserved-"):
            cell.update(status="UNAVAILABLE", evidence="cycle-7-planned-cells.json")
        elif name in metrics:
            cell.update(
                status=metrics[name]["status"],
                evidence="cycle-8-final-method-metrics.json",
            )
            if cell["status"] != "COMPLETED":
                cell["reason"] = metrics[name].get("reason")
        elif package == "WP07":
            cell.update(
                status=index["cells"][name]["status"],
                evidence="cycle-8-resident-index-benchmarks.json",
            )
        elif package == "WP06":
            result = width["models"][str(cell["model"])]["methods"][cell["policy"]]
            cell.update(
                research_gate=result["gate"], evidence="cycle-8-width-results.json"
            )
        elif package == "WP08":
            cell.update(
                status=extraction["cells"][cell["arm"] + "/" + cell["split"]]["status"],
                evidence="cycle-8-extraction-results.json",
            )
        elif package == "WP10/11":
            result = graphs["cells"][
                "/".join(cell[k] for k in ("arm", "method", "relation"))
            ]
            cell.update(
                status=result["status"],
                evidence="cycle-8-graph-pln-results.json",
                scope="Bounded relation-classification diagnostic; full lexical/scope H4 unavailable",
                propagation_admission=result["propagation_admission"],
            )
        elif package == "WP05":
            cell["evidence"] = (
                "cycle-8-multi-view-contracts.json; cycle-8-validation.json"
            )
        elif package == "WP13":
            if name.startswith("dialogue-"):
                key = name[len("dialogue-") :].replace("-", "/")
                if key not in dialogue["methods"]:
                    raise ValueError("Missing dialogue cell")
                cell["evidence"] = "cycle-8-dialogue-metrics.json"
            else:
                if name[len("active-") :] not in active["methods"]:
                    raise ValueError("Missing active cell")
                cell["evidence"] = "cycle-8-active-results.json"
        elif package == "WP09":
            cell["evidence"] = "cycle-8-leakage-annotation-audit.json"
            if name in {
                "annotation-scope",
                "annotation-unresolved",
                "annotation-human-review",
            }:
                cell.update(
                    status="UNAVAILABLE",
                    reason="Independent required annotation/review unavailable; no fabricated gold",
                )
            elif name == "annotation-lexical":
                cell["scope"] = (
                    "1,399 final mentions available; 5,000 mention and 200 ambiguous/multiword targets unmet"
                )
        elif package == "WP04":
            cell["evidence"] = (
                "cycle-8-metric-distillation-results.json; cycle-8-final-method-metrics.json"
            )
            if name == "retrieval-control-equal-cost-router":
                cell.update(
                    evidence="cycle-8-encoder-router-results.json",
                    scope="One-encoder nominal-budget control; actual measured budget/parity recorded separately",
                )
        elif package == "WP12":
            kind = name[len("calibration-") :]
            if not all(kind in v for v in calibration["methods"].values()):
                raise ValueError("Incomplete calibration family")
            cell["evidence"] = "cycle-8-calibration-results.json"
        elif package == "WP14":
            cell["evidence"] = "cycle-8-highwidth-admission-resume.json"
            if name.startswith("highwidth-4096-"):
                cell.update(
                    status="RESOURCE_BLOCKED",
                    reason="Independent 4096D run exceeds admitted main window; separate 14h CPU plan not executed; no partial fit substituted",
                )
            elif name == "highwidth-paid-compute":
                cell.update(
                    status="UNAUTHORIZED", reason="No paid GPU/API authorization"
                )
            elif name == "highwidth-higher-widths":
                cell.update(
                    status="DEFERRED",
                    reason="Independent family/license/resource admission required",
                )
            elif name == "highwidth-resume-contract":
                cell["scope"] = (
                    "Atomic/checksum/resume contract tested using small arrays; no completed 4096D shard claimed"
                )
            else:
                cell["scope"] = (
                    "Padding diagnosis plan completed; prior failed screen preserved; new 8B forwards not executed"
                )
        elif package == "WP01/15":
            cell["evidence"] = "cycle-8-validation.json; cycle-8-artifact-manifest.json"
            if name == "publication":
                cell["scope"] = (
                    "Local publication package and hash verification; remote Git/GitHub SHA checked separately after final commit"
                )
        else:
            raise ValueError("Unaccounted cell: " + name)
        cells.append(cell)
    counts = dict(Counter(c["status"] for c in cells))
    packages = defaultdict(Counter)
    for c in cells:
        packages[c["package"]][c["status"]] += 1
    result = dict(
        planned=len(cells),
        executed=counts.get("COMPLETED", 0) + counts.get("FAILED", 0),
        status_counts=counts,
        package_counts={k: dict(v) for k, v in packages.items()},
        cells=cells,
        accounting="Planned records include controls, contract tests and administrative checks; not 1,032 independent model fits. Failed attempts with successful retries remain in failure census, separate from final cell status.",
    )
    if len(cells) != 1032 or any(c["status"] == "PLANNED" for c in cells):
        raise ValueError("Incomplete exact cell accounting")
    save(PUBLIC / "cycle-8-planned-cells.json", result)
    save(root / "cell-results.json", result)
    return result


def manifest():
    paths = sorted(
        p
        for p in PUBLIC.glob("cycle-8-*")
        if p.is_file() and p.name != "cycle-8-artifact-manifest.json"
    )
    paths += sorted(Path("experiments/semantic").glob("cycle8_*.py"))
    paths += [
        Path(p)
        for p in (
            "perception/concept_memory.py",
            "perception/metric_learning.py",
            "perception/constrained_observations.py",
            "perception/paired_checkpoint.py",
            "tests/test_semantic_cycle8.py",
            "iter-cycle-8-codex-instructions.md",
        )
    ]
    value = dict(
        schema="cycle8-public-artifacts-v1",
        files={str(p): sha(p) for p in paths},
        excludes="This manifest itself, raw licensed text, model weights, vector caches and private job logs; remote publication SHA verified after commit",
    )
    save(PUBLIC / "cycle-8-artifact-manifest.json", value)
    verify_manifest()


def verify_manifest():
    value = json.loads((PUBLIC / "cycle-8-artifact-manifest.json").read_text())
    for name, checksum in value["files"].items():
        if sha(name) != checksum:
            raise ValueError("Public artifact changed: " + name)
    print(
        json.dumps(dict(status="PASS", verified_public_artifacts=len(value["files"]))),
        flush=True,
    )


def audit(root):
    def tree(revision):
        return {
            line.split("\t", 1)[1]: line.split("\t", 1)[0]
            for line in subprocess.check_output(
                ["git", "ls-tree", "-r", revision], text=True
            ).splitlines()
        }

    baseline, current = tree(BASELINE), tree("HEAD")
    altered = [
        name for name, identity in baseline.items() if current.get(name) != identity
    ]
    working_tree_altered = [
        name
        for name in subprocess.check_output(
            ["git", "diff", "--name-only", BASELINE, "--"], text=True
        ).splitlines()
        if name in baseline
    ]
    if altered or working_tree_altered:
        raise ValueError("Frozen baseline paths changed: " + str(altered))
    original = read("plan", root)["cells"]
    final = read("cell-results", root)["cells"]
    if {r["id"] for r in original} != {r["id"] for r in final} or len(final) != len(
        {r["id"] for r in final}
    ):
        raise ValueError("Planned/final identities differ or duplicate")
    jobs = receipts(root)
    if any(v["status"] == "RUNNING" for v in jobs.values()):
        raise ValueError("Research jobs remain running")

    def invalid(value):
        raise ValueError("Nonstandard JSON numeric value: " + value)

    files = sorted(PUBLIC.glob("cycle-8-*.json"))
    for path in files:
        json.loads(path.read_text(), parse_constant=invalid)
    result = dict(
        status="PASS",
        baseline=BASELINE,
        baseline_tracked_paths=len(baseline),
        prior_paths_changed=altered,
        prior_working_tree_paths_changed=working_tree_altered,
        exact_planned_final_identity_match=True,
        unique_records=len(final),
        public_json_files_checked=len(files),
        all_registered_jobs_closed=True,
        registered_attempts=len(jobs),
        failed_attempts=[k for k, v in jobs.items() if v["status"] == "FAILED"],
        jobs_have_log_hashes=all("log_sha256" in v for v in jobs.values()),
        original_instructions_sha256=sha("iter-cycle-8-codex-instructions.md"),
        artifact_manifest="Generated after this audit; excludes itself to avoid a self-hash cycle",
        remote_publication="Local packaging audit only; final Git and GitHub API SHA verified after commit/push",
    )
    save(PUBLIC / "cycle-8-publication-audit.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=["resources", "validate", "cells", "audit", "manifest", "verify"],
    )
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    if a.stage in {"manifest", "verify"}:
        {"manifest": manifest, "verify": verify_manifest}[a.stage]()
    else:
        {
            "resources": resources,
            "validate": validate,
            "cells": cell_registry,
            "audit": audit,
        }[a.stage](Path(a.root))
