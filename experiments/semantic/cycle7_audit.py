"""Text-free leakage, input completion and bounded-resource publication receipts."""

import argparse
import json
import os
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle7_corpus import NearIndex, load, previous_contexts, sha
from .cycle7_extract import MODES, Data, PairCache
from .cycle7_lock import SEALED


def disjoint(rows, fields):
    report = {}
    for field in fields:
        owners = {}
        for row in rows:
            value = row[field]
            owners.setdefault(value, set()).add(row["split"])
        collisions = [digest(k) for k, splits in owners.items() if len(splits) > 1]
        report[field] = dict(groups=len(owners), cross_split_collisions=collisions)
        if collisions:
            raise ValueError("Cross-split leakage: " + field)
    return report


def leakage(root):
    root = Path(root)
    if any((root / name).stat().st_mode & 0o777 for name in SEALED):
        raise ValueError("This preflight audit requires sealed final annotations")
    rows, inventory = load(root)
    report = dict(
        stage="Before final label release",
        uid=os.getuid(),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        final_label_modes={
            name: oct((root / name).stat().st_mode & 0o777) for name in SEALED
        },
        fews=dict(
            observations=len(rows),
            inventory=len(inventory),
            splits=disjoint(rows, ("document", "expression", "context_hash")),
        ),
        corpus_checksums={
            name: sha(root / name)
            for name in ("corpus-summary.json", "sgd-summary.json")
        },
    )
    prior = NearIndex()
    prior_inputs = 0
    for text in previous_contexts():
        prior.add(text)
        prior_inputs += 1
    for concept in inventory:
        prior.add(concept["definition"])
    repeated = []
    for row in rows:
        match = prior.match(row["text"])
        if match:
            repeated.append(dict(id=row["id"], kind=match))
    report["fews"]["previous_and_inventory_context_matches"] = repeated
    report["previous_input_records"] = prior_inputs
    if repeated:
        raise ValueError("Prepared FEWS contains a context matching prior evidence")
    for row in rows:
        prior.add(row["text"])
    previous = [
        json.loads(line) for line in Path(".semantic/cycle-6/rows.jsonl").open()
    ]
    report["fews"]["cycle6_group_overlap"] = {
        key: len({r[key] for r in rows} & {r[key] for r in previous})
        for key in ("document", "expression", "context_hash")
    }
    if any(report["fews"]["cycle6_group_overlap"].values()):
        raise ValueError("Cycle 7 FEWS overlaps prior evaluation groups")
    sgd = json.loads((root / "sgd-corpus.json").read_text())
    previous_sgd = json.loads(Path(".semantic/cycle-6/sgd-corpus.json").read_text())[
        "final"
    ]
    previous_sgd_ids = {d["id"] for d in previous_sgd}
    previous_sgd_contexts = NearIndex()
    for dialogue in previous_sgd:
        previous_sgd_contexts.add("\n".join(t["text"] for t in dialogue["turns"]))
    prior_final_matches = []
    seen = NearIndex()
    ids, turns, matches = set(), set(), []
    for split, dialogues in sgd.items():
        for dialogue in dialogues:
            assert dialogue["id"] not in ids
            ids.add(dialogue["id"])
            if split == "final":
                assert "labels" not in dialogue
            for turn in dialogue["turns"]:
                assert turn["id"] not in turns
                turns.add(turn["id"])
            whole = "\n".join(t["text"] for t in dialogue["turns"])
            if split == "final" and (
                dialogue["id"] in previous_sgd_ids or previous_sgd_contexts.match(whole)
            ):
                prior_final_matches.append(
                    dict(
                        id=dialogue["id"],
                        kind="previous final dialogue ID or whole-context match",
                    )
                )
            match = prior.match(whole) or seen.match(whole)
            if match:
                matches.append(dict(id=dialogue["id"], kind=match))
            seen.add(whole)
    report["sgd"] = dict(
        dialogues=len(ids),
        all_speaker_turns=len(turns),
        whole_dialogue_matches=matches,
        prior_final_dialogue_matches=prior_final_matches,
        duplicate_unit="Whole dialogue, not shared short greetings",
    )
    if matches or prior_final_matches:
        save(root / "leakage-failed-attempt.json", report)
        raise ValueError("Prepared SGD has whole-dialogue duplicate leakage")
    report.update(
        status="PASS",
        label_coverage="Exact final key coverage asserted at packaging and rechecked by each final loader after committed locks",
        near_duplicate_rule="Normalized exact or five-token-shingle Jaccard >= .8",
        inventory_exposure="Public definitions/aliases exposed before inference; final examples and annotations excluded from fitting",
        prior_evaluations="Cycles 1-6 remain development/regression only",
        pretraining_overlap="UNKNOWN",
        independent_human_review=False,
        unresolved_context_gold="UNAVAILABLE",
        source_group_limitation="Normalized FEWS author/title proxies cannot prove variant-title or edition independence",
    )
    save(root / "leakage-audit.json", report)
    save("docs/semantic-perception/cycle-7-leakage-audit.json", report)
    print(
        json.dumps({k: report[k] for k in ("status", "stage", "final_label_modes")}),
        flush=True,
    )


def resources(root):
    root = Path(root)
    jobs = []
    count = unhealthy = 0
    max_rss = max_disk = max_gap = 0
    min_free = float("inf")
    for path in sorted((root / "jobs").glob("*.json")):
        if path.name.endswith(".lease.json"):
            continue
        job = json.loads(path.read_text())
        sample_path = path.with_suffix(".samples.jsonl")
        for line in sample_path.open() if sample_path.exists() else ():
            sample = json.loads(line)
            count += 1
            unhealthy += not sample["healthy"]
            max_rss = max(max_rss, sample["rss_bytes"])
            max_disk = max(max_disk, sample["artifact_bytes"])
            min_free = min(min_free, sample["free_bytes"])
            max_gap = max(max_gap, sample["gap_seconds"])
        job["samples_sha256"] = sha(sample_path) if sample_path.exists() else None
        log_path = path.with_suffix(".log")
        job["log_sha256"] = sha(log_path) if log_path.exists() else None
        jobs.append(job)
    tier = json.loads((root / "primary-tier.json").read_text())
    periods = sorted(
        (
            datetime.fromisoformat(j["started_utc"]).timestamp(),
            datetime.fromisoformat(j["completed_utc"]).timestamp(),
        )
        for j in jobs
        if j["inference"] and j.get("completed_utc")
    )
    union = 0.0
    end = 0.0
    for begin, stop in periods:
        union += max(0, stop - max(begin, end))
        end = max(end, stop)
    report = dict(
        tier=tier,
        numerical_tier=json.loads((root / "numerical-tier.json").read_text()),
        limits=json.loads((root / "resource-limits.json").read_text()),
        aggregate_sample_count=count,
        unhealthy_samples=unhealthy,
        maximum_sampled_aggregate_rss_bytes=max_rss,
        maximum_sampled_cycle7_artifact_bytes=max_disk,
        minimum_sampled_free_disk_bytes=min_free if count else None,
        maximum_observed_sample_gap_seconds=max_gap,
        monitored_inference_job_wall_union_seconds=union,
        last_inference_job_completed_epoch=end,
        neural_tier_overrun=end > tier["deadline_epoch"],
        api_spend_usd=0,
        paid_calls=0,
        local_compute_cost="Unmetered CPU/electricity/disk/bandwidth; no dollar estimate",
        monitoring_scope="Aggregate registered experiment process trees, excluding unrelated host workloads; sampled peaks, not continuous maxima",
        contention="CPU-only fits/audits overlapped some neural jobs; throughput is shared-machine measurement",
        status_counts=dict(Counter(j["status"] for j in jobs)),
        jobs=jobs,
    )
    save(root / "resource-report.json", report)
    save("docs/semantic-perception/cycle-7-resource-report.json", report)
    return report


def completion(root):
    root = Path(root)
    data = Data(root)
    report = dict(native={}, candidates={})
    for model in range(3):
        cache = Cache(data, model, MODES[model])
        report["native"][str(model)] = dict(
            expected=len(data.items),
            completed=len(cache.completed),
            missing=len(data.items) - len(cache.completed),
            space_id=cache.identity["space_id"],
        )
    for model, template in ((0, "meaning"), (1, "json")):
        for template in (template,):
            cache = PairCache(data, model, template)
            report["candidates"][f"{model}/{template}"] = dict(
                expected_full=len(data.pairs),
                completed=len(cache.completed),
                failed=int((~cache.valid[list(cache.completed)]).sum()),
                scorer_id=cache.identity["scorer_id"],
            )
    save(root / "input-completion.json", report)
    save("docs/semantic-perception/cycle-7-input-completion.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["leakage", "resources", "completion"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    {"leakage": leakage, "resources": resources, "completion": completion}[a.stage](
        a.root
    )
