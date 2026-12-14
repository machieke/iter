"""Pre-final locked gate/statistics code. No post-label threshold selection."""

import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .cycle14_common import interval
from .cycle4_corpus import save

ENDPOINTS = (
    "mention_precision",
    "mention_recall",
    "identity_f1",
    "argument_f1",
    "role_f1",
    "grouping_f1",
    "candidate_recall",
    "relation_f1",
)
GAIN = 0.05
NI = 0.02


def paired(records, arm, baseline, key):
    by = defaultdict(dict)
    for r in records:
        by[r["id"]][r["arm"]] = r
    groups = defaultdict(list)
    for rows in by.values():
        if arm not in rows or baseline not in rows:
            raise ValueError("Missing paired source")
        groups[rows[arm]["source"]].append(key(rows[arm]) - key(rows[baseline]))
    result = interval([float(np.mean(v)) for v in groups.values()])
    result["gain_pass"] = result.get("mean", -1) >= GAIN and result.get("lower", -1) > 0
    result["noninferiority_pass"] = result.get("lower", -1) > -NI
    return result


def macro(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r["source"]].append(key(r))
    result = interval([float(np.mean(v)) for v in groups.values()])
    result["estimand"] = "Source mean; not a pooled micro interval"
    return result


def micro(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r["source"]].append(r)
    counts = np.asarray(
        [[sum(key(r)[i] for r in g) for i in range(3)] for g in groups.values()]
    )
    values = np.random.default_rng(14).integers(0, len(counts), (10000, len(counts)))
    boot = counts[values].sum(1)
    total = counts.sum(0)
    result = dict(
        groups=len(counts),
        replicates=10000,
        seed=14,
        estimand="Pooled micro; source bootstrap recomputes counts",
    )
    for name, i in [("precision", 1), ("recall", 2)]:
        samples = boot[:, 0] / np.maximum(1, boot[:, i])
        result[name] = dict(
            value=float(total[0] / max(1, total[i])),
            lower=float(np.quantile(samples, 0.025)),
            upper=float(np.quantile(samples, 0.975)),
        )
    return result


def semantic(role_results, component_results, selection):
    roles = json.loads(Path(role_results).read_text())["records"]
    components = json.loads(Path(component_results).read_text())["records"]
    arm = selection["role"]["model"] + "/" + selection["role"]["assignment"]
    contrasts = {
        k: paired(roles, arm, "reference", lambda r, k=k: r[k]["f1"])
        for k in ["argument", "role", "grouping"]
    }
    gain = contrasts["role"]["gain_pass"] or contrasts["grouping"]["gain_pass"]
    preserve = all(v["noninferiority_pass"] for v in contrasts.values())
    comp = {}
    for armname in ["role-only", "relation-only"]:
        keys = {
            "mention_precision": lambda r: r["mention"]["precision"],
            "mention_recall": lambda r: r["mention"]["recall"],
            "identity_f1": lambda r: r["identity"]["coreference"]["f1"],
            "candidate_recall": lambda r: r["candidate_recall"],
            "relation_f1": lambda r: r["relation"]["f1"],
        }
        comp[armname] = {
            k: paired(components, armname, "reference", f) for k, f in keys.items()
        }
    return dict(
        primary_family=list(ENDPOINTS),
        composition=dict(
            status="PASS" if gain and preserve else "FAIL",
            contrasts=contrasts,
            cohort="54 fresh UP source groups; heads only; frame sense not evaluated",
        ),
        component_regression=comp,
        selection_identity="UNAVAILABLE_FRESH_COHORT",
        relation_improvement="UNAVAILABLE_FRESH_COHORT",
        independent_commitment="BLOCKED_ANNOTATION",
        independent_graph_query="BLOCKED_ANNOTATION",
    )


def latency(values):
    a = np.asarray(values, float)
    return dict(
        n=len(a),
        p50=float(np.quantile(a, 0.5)) if len(a) else None,
        p95=float(np.quantile(a, 0.95)) if len(a) else None,
        max=float(a.max()) if len(a) else None,
    )


def runtime(matrix_file):
    data = json.loads(Path(matrix_file).read_text())
    result = {}
    for load in ["idle", "loaded"]:
        rows = [r["result"] for r in data["records"] if r["cell"]["load"] == load]
        times = [t for r in rows for t in r.get("tool_seconds", [])]
        complete = len(rows) == 12 and all(r["status"] == "PASS" for r in rows)
        result[load] = dict(
            status="PASS" if complete else "FAIL",
            deadline_gate="PASS"
            if len(rows) == 12
            and all(
                r.get("tool_calls") == 10
                and r.get("tool_deadline_misses") == 0
                and all(t < 5 for t in r.get("tool_seconds", []))
                for r in rows
            )
            else "FAIL",
            progress_gate="PASS"
            if len(rows) == 12
            and all(
                r.get("terminal_exact")
                and not r.get("unexpected_unavailability", 0)
                and r.get("supported_query_quality_exact")
                for r in rows
            )
            else "FAIL",
            integrity_gate="PASS"
            if len(rows) == 12
            and all(
                r.get("restart_exact")
                and r.get("correction_in_flight")
                and r.get("supported_query_quality_exact")
                for r in rows
            )
            else "FAIL",
            runs=len(rows),
            tool_latency=latency(times),
            batch_latency=latency([r["seconds"] for r in rows]),
            first_useful=latency(
                [
                    r["first_useful_supported_query_seconds"]
                    for r in rows
                    if r.get("first_useful_supported_query_seconds") is not None
                ]
            ),
            deadline_misses=sum(r.get("tool_deadline_misses", 0) for r in rows),
            completed=sum(r.get("queue", {}).get("done", 0) for r in rows),
            cancelled=sum(r.get("queue", {}).get("cancelled", 0) for r in rows),
            pending=sum(
                r.get("queue", {}).get("pending", 0)
                + r.get("queue", {}).get("running", 0)
                for r in rows
            ),
            failed=sum(r.get("queue", {}).get("failed", 0) for r in rows),
            failures=[i for i, r in enumerate(rows) if r["status"] != "PASS"],
        )
    result["scope"] = (
        "Finite authored fixtures with scripted transport, all ordinary deadlines 5s; no production reliability or independent task utility inference"
    )
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--roles")
    p.add_argument("--components")
    p.add_argument("--matrix")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = (
        runtime(a.matrix)
        if a.matrix
        else semantic(
            a.roles,
            a.components,
            json.loads(
                Path("docs/semantic-perception/cycle-14-selection.json").read_text()
            ),
        )
    )
    save(a.output, result)
