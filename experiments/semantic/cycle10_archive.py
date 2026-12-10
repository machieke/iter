"""Archive completed jobs, failure accounting and private artifact hashes."""

import json
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_corpus import sha


def run():
    root = Path(".semantic/cycle-10")
    docs = Path("docs/semantic-perception")
    jobs = [
        json.loads(p.read_text())
        for p in (root / "jobs").glob("*.json")
        if not p.name.endswith(".lease.json")
    ]
    assert all(j["status"] != "RUNNING" for j in jobs)
    samples = [
        json.loads(line)
        for p in (root / "jobs").glob("*.samples.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert all(s["healthy"] for s in samples)
    resources = dict(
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
        jobs=sorted(jobs, key=lambda j: j["started_utc"]),
        scope="All supervised Cycle 10 process trees and new root artifacts; existing assets/environment and checkout copies excluded. Metadata export, hash and array-equality publication audits are outside the child supervisor. Shared host had unrelated CPU work; timings are not isolated benchmarks.",
    )
    save(docs / "cycle-10-resources.json", resources)
    resolutions = {
        "integrated-main-1": "Harness omitted the normal PeTTa working_dir setup; imports were unavailable. Fixed before final labels.",
        "integrated-main-2": "Harness resolved bridge libraries against the source checkout rather than isolated runtime directory. Fixed before final labels.",
        "contextual-tests-1": "Parser assigned different governor lemmas to identical hummed surfaces (NUM/VERB), causing a provisional false split. Frozen compatibility now uses observed governor surface; regression passes.",
    }
    failures = {
        j["name"]: dict(
            receipt=j,
            resolution=resolutions.get(
                j["name"], "See retained job log; unresolved failure must be disclosed"
            ),
        )
        for j in jobs
        if j["status"] == "FAILED"
    }
    cells = json.loads((docs / "cycle-10-cell-registry.json").read_text())
    save(
        docs / "cycle-10-failure-census.json",
        dict(
            unexpected_failed_jobs=failures,
            successful_job_anomalies={
                "integrated-main-3": "Interaction/restart assertions passed but forced SIGTERM produced SWI/Janus exit 139. Not accepted as clean main shutdown; replaced by normal opt-in bounded main return in main-4 and fresh-main."
            },
            superseded_diagnostics={
                "relations-development": "Initial diagnostic omitted unmatched endpoint predictions from its precision denominator. Corrected before final lock; development-2 and final preserve them. Selection used annotated-positive F1, unchanged by denominator repair.",
                "graph-development": "Earlier development lacks supplementary baseline96 and latest quote/dispatch mechanics; selection uses unchanged chunk-development criterion. Final and fresh scenarios use fully frozen source.",
            },
            expected_faults="Native rollback, interrupted durable intent, immutable identity conflicts, corrupt journal, query bounds, cancellation, incompatible scorer contract, unsafe root rejection and absent sender correction are regression checks",
            cells=cells["cells"],
            gates=cells["gates"],
            no_post_final_model_or_threshold_tuning=True,
            tokenizer_notice="Intentional full-text tokenization can report >512 tokens; actual encoder forwards use explicit <=512 windows, no silent truncation",
            annotation_integrity="Post-final audit found 23 repeated occurrence/entity annotation entries and one source assigning an exact span to multiple entities. Primary metrics remain frozen; unique-occurrence recognition/transfer and valid-partition cluster sensitivity results are published separately.",
            reasoning_coverage="One of six authored texts (Did the engine overheat?) produced no event; the six actual event queries come from five texts, including two events in the contradiction fixture. Only two queries are informative; independent utility remains blocked.",
        ),
    )
    artifacts = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (
            path.is_symlink()
            or not path.is_file()
            or any(p in {".git", "__pycache__"} for p in relative.parts)
        ):
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        if not mode & stat.S_IRUSR:
            path.chmod(mode | stat.S_IRUSR)
        try:
            artifacts.append(
                dict(path=str(relative), bytes=path.stat().st_size, sha256=sha(path))
            )
        finally:
            path.chmod(mode)
    save(
        docs / "cycle-10-artifacts.json",
        dict(
            root=str(root),
            files=len(artifacts),
            bytes=sum(p["bytes"] for p in artifacts),
            scope="Private run artifacts only; raw licensed text/labels/weights remain outside Git. Excludes git internals, bytecode and symlinks. Final publication receipt is generated after this manifest.",
            artifacts=artifacts,
        ),
    )
    print(
        json.dumps(
            {
                k: resources[k]
                for k in [
                    "counts",
                    "peak_aggregate_registered_rss_bytes",
                    "peak_sampled_artifact_bytes",
                    "minimum_free_disk_bytes",
                    "maximum_sampling_gap_seconds",
                ]
            }
        )
    )
    print(
        json.dumps(dict(files=len(artifacts), bytes=sum(p["bytes"] for p in artifacts)))
    )


if __name__ == "__main__":
    run()
