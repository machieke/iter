"""Reconcile original supervised receipts and nested costs without new inference."""

import json
from collections import Counter
from unittest.mock import patch
from . import report_cycle17_evidence as previous
from .cycle18_common import ROOT, PUBLIC
from .cycle18_report import read, trace_cost
from .cycle4_corpus import save
from .cycle8_corpus import sha


def lines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def main():
    # Reuse the audited resource calculation, redirecting its only output.
    with (
        patch.object(previous, "ROOT", ROOT),
        patch.object(previous, "PUBLIC", PUBLIC),
        patch.object(
            previous,
            "save",
            lambda path, value: save(PUBLIC / "cycle-18-resource-ledger.json", value),
        ),
    ):
        resource = previous.resources()
    operations = {}
    for path in sorted(ROOT.glob("*/trace.jsonl")):
        forwards, tokens, phases = {}, {}, Counter()
        waits = []
        for row in lines(path):
            phase = row.get("phase")
            phases[phase] += 1
            if phase == "progress":
                pid = row["pid"]
                forwards[pid] = max(forwards.get(pid, 0), row.get("forwards", 0))
                tokens[pid] = max(tokens.get(pid, 0), row.get("tokens", 0))
            if phase in {"readiness_wait", "readiness_wait_v18"}:
                waits.append(row)
        helpers = list(lines(path.parent / "dynamic-trace.jsonl"))
        lifetimes = list(lines(path.parent / "dynamic-lifetimes.jsonl"))
        result = read(path.parent / "results.json", {})
        operations[path.parent.name] = dict(
            **trace_cost(path.parent),
            trace_phases=dict(phases),
            observed_forwards=sum(forwards.values()) if forwards else None,
            observed_tokens=sum(tokens.values()) if tokens else None,
            observed_helper_calls=len(helpers),
            helper_parent_lifetime_count=len(lifetimes),
            helper_parent_lifetime_seconds=sum(r["seconds"] for r in lifetimes)
            if lifetimes
            else None,
            readiness_observations=waits,
            budget_decisions=read(path.parent / "budget-decisions.json"),
            retries=result.get("retries"),
            stamps=result.get("stamps"),
            trace_sha256=sha(path),
        )
    save(
        PUBLIC / "cycle-18-operation-costs.json",
        dict(
            attempts=operations,
            counter_scope="Nested spans are not additive charged time. Progress counters may omit interrupted tails; absent counters are unknown. CPU accounting is sampled and excludes editing/reporting.",
        ),
    )
    save(
        PUBLIC / "cycle-18-rehearsals.json",
        {
            p.name: read(p / "results.json")
            for p in ROOT.glob("rehearsal-*")
            if p.is_dir()
        },
    )
    save(
        PUBLIC / "cycle-18-readiness-accounting.json",
        dict(
            production_wait_seconds=3,
            probe_bound=13,
            extra_assembly_observations=1,
            internal_tool_seconds=4,
            outer_helper_seconds=5,
            diagnostic=read(ROOT / "diagnostic-2-protocol/results.json"),
            unresolved_job_receipts=[
                j["name"] for j in resource["jobs"] if j["status"] == "RUNNING"
            ],
            cleanup_remaining=[r for r in resource["cleanup"] if r["remaining"]],
        ),
    )


if __name__ == "__main__":
    main()
