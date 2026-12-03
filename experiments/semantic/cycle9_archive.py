"""Export completed resource receipts and hashes; no model or semantic execution."""

import argparse
import json
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(root):
    root = Path(root)
    docs = Path("docs/semantic-perception")
    jobs = [
        json.loads(p.read_text())
        for p in (root / "jobs").glob("*.json")
        if not p.name.endswith(".lease.json")
    ]
    assert all(j["status"] != "RUNNING" for j in jobs)
    samples = []
    for path in (root / "jobs").glob("*.samples.jsonl"):
        samples += [json.loads(line) for line in path.read_text().splitlines()]
    assert all(s["healthy"] for s in samples)
    resource = dict(
        exported_utc=datetime.now(timezone.utc).isoformat(),
        limits=json.loads((root / "resource-limits.json").read_text()),
        primary_tier=json.loads((root / "primary-tier.json").read_text()),
        numerical_tier=json.loads((root / "numerical-tier.json").read_text()),
        counts=dict(Counter(j["status"] for j in jobs)),
        sample_count=len(samples),
        peak_aggregate_registered_rss_bytes=max(s["rss_bytes"] for s in samples),
        peak_sampled_artifact_bytes=max(s["artifact_bytes"] for s in samples),
        minimum_free_disk_bytes=min(s["free_bytes"] for s in samples),
        maximum_sampling_gap_seconds=max(s["gap_seconds"] for s in samples),
        all_resource_samples_healthy=True,
        first_sample_utc=min(s["utc"] for s in samples),
        last_sample_utc=max(s["utc"] for s in samples),
        paid_api_or_gpu_calls=0,
        scope="Aggregate registered Cycle 9 process trees and new artifacts under the Cycle 9 root; existing environments/weights and checkout copies excluded from artifact bytes; metadata export not a research job",
        jobs=sorted(jobs, key=lambda j: j["started_utc"]),
    )
    save(docs / "cycle-9-resources.json", resource)
    failures = {j["name"]: j for j in jobs if j["status"] == "FAILED"}
    notes = {
        "atom-engineering-tests-2": "Development native identity check used an improper root list unsupported by PeTTa match; corrected before final locks; subsequent tests passed.",
        "fresh-corpus-rebuild": "Reproduction output root had not been created; retried with a new precreated root; all three locked corpus hashes match. No labels or cohort rules changed.",
        "fresh-agent-channel": "Actual Python 3.8 tool import rejected formatting-only parenthesized context managers; equivalent nested with syntax repaired under a recorded compatibility amendment. Fresh actual agent receipt and complete 245-test suite passed afterward.",
    }
    assert set(failures) <= set(notes)
    save(
        docs / "cycle-9-failure-census.json",
        dict(
            unexpected_failed_jobs={
                name: dict(receipt=value, resolution=notes[name])
                for name, value in failures.items()
            },
            expected_fault_injections="Native rollback, interrupted durable intent, immutable identity conflicts, corrupt journal, query bound, cancellation and unsafe root rejection are passing engineering tests",
            development_changes="Oracle substitution/scoring revised on development only; all preliminary development outputs retained; no semantic model or metric changes after final release",
            final_automatic_graph_cells=448,
            final_oracle_graph_cells=256,
            final_graph_failed_inputs=0,
            final_neural_measured_cells=96,
            final_neural_failed_inputs=0,
            blocked=dict(
                full_semantic_gates="Missing independent contextual graph, scope, QA and correction gold; 0/200 independently reviewed messages and 0/100 sequences",
                calibration="No independent lexical ambiguity/evidence-reliability labels; no fitted posterior",
                cross_model_alignment="Cycle 8 BGE layer 12 first-target carrier differs from Cycle 9 layer 24 contextual mean/head/window carriers",
                automatic_wikidata_relations="Unsupported output schema; all 2191 final gold relations remain missed in automatic arms",
                learned_relational_compatibility="No independently reviewed end-to-end comparison; actual diagnostic PLN and native joins executed",
                high_width="Not admitted into this primary atomization cycle; prior 4096D/BF16 failures remain unchanged",
            ),
        ),
    )
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (
            path.is_symlink()
            or not path.is_file()
            or any(x in {".git", "__pycache__"} for x in relative.parts)
        ):
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        if not mode & stat.S_IRUSR:
            path.chmod(mode | stat.S_IRUSR)
        try:
            files.append(
                dict(path=str(relative), bytes=path.stat().st_size, sha256=sha(path))
            )
        finally:
            path.chmod(mode)
    save(
        docs / "cycle-9-artifacts.json",
        dict(
            root=".semantic/cycle-9",
            scope="Private execution artifacts; raw licensed text/labels/weights are not copied into Git; excludes git internals, bytecode and symlinks",
            files=len(files),
            bytes=sum(p["bytes"] for p in files),
            artifacts=files,
        ),
    )
    print(
        json.dumps(
            {
                k: resource[k]
                for k in (
                    "counts",
                    "peak_aggregate_registered_rss_bytes",
                    "peak_sampled_artifact_bytes",
                    "minimum_free_disk_bytes",
                    "maximum_sampling_gap_seconds",
                    "all_resource_samples_healthy",
                )
            }
        )
    )
    print(
        json.dumps(
            dict(
                artifact_files=len(files), artifact_bytes=sum(p["bytes"] for p in files)
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-9")
    run(parser.parse_args().root)
