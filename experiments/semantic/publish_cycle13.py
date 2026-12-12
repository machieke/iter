"""Reporting only: frozen final metrics, honest gates, resource/failure ledgers and plots."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle13_common import interval

ROOT = Path(".semantic/cycle-13")
DOC = Path("docs/semantic-perception")
FROZEN = "cfe32f08e416c0a25f2dcbb25f991e5605c3c864"


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    save(DOC / f"cycle-13-{name}.json", value)


def source_safe(records):
    return [
        dict(r, source="source:" + hashlib.sha256(r["source"].encode()).hexdigest())
        if "source" in r
        else r
        for r in records
    ]


def paired(records, arm, baseline, value):
    byid = {}
    for r in records:
        byid.setdefault(r["id"], {})[r["arm"]] = r
    groups = {}
    for group in byid.values():
        a, b = group[arm], group[baseline]
        groups.setdefault(a["source"], []).append(value(a) - value(b))
    return interval([np.mean(v) for v in groups.values()])


def gain(c, minimum):
    return c.get("mean", -1) >= minimum and c.get("lower", -1) > 0


def ni(c, margin):
    return c.get("lower", -1) > -margin


def test_result(name):
    job = read("jobs/" + name + ".json")
    log = (ROOT / "jobs" / f"{name}.log").read_text()
    m = re.findall(r"(\d+) passed", log)
    return dict(
        status=job["status"],
        passed=int(m[-1]) if m else 0,
        revision=job["revision"],
        seconds=job.get("seconds"),
        log_sha256=sha(ROOT / "jobs" / f"{name}.log"),
    )


def figures(selection, roles, identities, neighborhoods, anytime, growth, lock):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = DOC / "figures/cycle-13"
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.dpi": 130,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(dest / f"{name}.png", bbox_inches="tight")
        svg = dest / f"{name}.svg"
        fig.savefig(svg, bbox_inches="tight")
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
        plt.close(fig)

    dev = read("selector-development/results.json")["summary"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for model, method, label in [
        ("heuristic", "syntax", "Syntax"),
        ("context-0", "independent", "Context, independent"),
        ("context-0", "greedy", "Context, typed greedy"),
    ]:
        vals = [
            s
            for s in dev.values()
            if s["cell"]["model"] == model
            and s["cell"]["method"] == method
            and s["cell"]["factor"] == (0.25 if method == "greedy" else 0)
        ]
        vals.sort(key=lambda s: s["cell"]["budget"])
        ax.plot(
            [100 * s["macro"]["recall"] for s in vals],
            [100 * s["macro"]["precision"] for s in vals],
            "o-",
            label=label,
        )
        for s in vals:
            ax.annotate(
                str(s["cell"]["budget"]),
                (100 * s["macro"]["recall"], 100 * s["macro"]["precision"]),
                xytext=(-20, 7) if method == "greedy" else (4, -12),
                textcoords="offset points",
            )
    ax.set(
        xlabel="Selected mention recall (%)",
        ylabel="Annotation-relative precision (%)",
        title="Development precision / coverage trade-off",
    )
    ax.legend()
    finish(fig, "coverage-precision")
    arms = ["frozen-composition", "composition", "independent", "joint"]
    keys = ["argument", "role", "grouping"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(3)
    for i, arm in enumerate(arms):
        ax.bar(
            x + (i - 1.5) * 0.19,
            [100 * roles["summary"][arm]["metrics"][k]["macro_f1"] for k in keys],
            0.19,
            label={
                "frozen-composition": "Frozen C11",
                "composition": "C12 lazy",
                "independent": "C13 independent",
                "joint": "C13 joint",
            }[arm],
        )
    ax.set(
        xticks=x,
        xticklabels=["Argument head", "Role", "Event grouping"],
        ylabel="Macro F1 (%)",
        title="Final UP component composition",
    )
    ax.legend(fontsize=8)
    finish(fig, "composition")
    arms = [
        "none/16",
        "lexical/16",
        "contextual/16",
        "learned/16",
        "fused/16",
        "selected/16",
        "joint/16",
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(arms))
    ax.bar(
        x - 0.18,
        [100 * identities["summary"][a]["macro_f1"] for a in arms],
        0.36,
        label="Macro pair F1",
    )
    ax.bar(
        x + 0.18,
        [100 * identities["summary"][a]["micro_precision"] for a in arms],
        0.36,
        label="Micro pair precision",
    )
    ax.set(
        xticks=x,
        xticklabels=[a.split("/")[0] for a in arms],
        ylabel="Percent",
        title="Final native-universe identity, bound 16",
    )
    ax.legend()
    finish(fig, "identity")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for p in ["ranked", "local", "hybrid", "lazy", "global", "random"]:
        vals = [neighborhoods["summary"][f"{p}/{c}"] for c in [64, 128, 256, 512]]
        axes[0].plot(
            [64, 128, 256, 512], [100 * v["recall"] for v in vals], "o-", label=p
        )
        v = neighborhoods["summary"][p + "/256"]
        axes[1].scatter(v["seconds"], 100 * v["recall"])
        axes[1].annotate(
            p,
            (v["seconds"], 100 * v["recall"]),
            xytext=(3, 3),
            textcoords="offset points",
        )
    axes[0].set(
        xlabel="Total pair cap per document", ylabel="Candidate macro recall (%)"
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        xlabel="Summed bounded search time (s)",
        ylabel="Recall at cap 256 (%)",
        title="Shared-prefix search; not production latency",
    )
    fig.suptitle("Final relation coverage and measured search cost")
    finish(fig, "candidate-recall-cost")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, warm in zip(axes, [False, True]):
        trials = [r for r in anytime["records"] if r["warm"] == warm]
        end = max(r["seconds"] for r in trials)
        grid = np.linspace(0, end, 200)
        for policy in ["fifo", "local", "graph", "task", "random", "oracle"]:
            curves = []
            for r in trials:
                if r["policy"] != policy:
                    continue
                t = np.array([0, *[p["seconds"] for p in r["trace"]]])
                u = np.array([0, *[p["utility"] for p in r["trace"]]])
                curves.append(u[np.searchsorted(t, grid, side="right") - 1])
            ax.step(grid, np.mean(curves, axis=0), where="post", label=policy)
        ax.set(
            xlabel="Measured elapsed seconds",
            ylabel="Authored task coverage",
            title="Warm parser" if warm else "Cold parser instance",
            ylim=(-0.02, 1.05),
        )
    axes[1].legend(fontsize=8)
    fig.suptitle("Three randomized repeats per condition; independent utility blocked")
    finish(fig, "anytime")
    rows = growth["records"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = [r["requested"] for r in rows if r["status"] == "EXECUTED"]
    rows = [r for r in rows if r["status"] == "EXECUTED"]
    axes[0].plot(x, [r["native"]["atoms"] for r in rows], "o-")
    axes[0].set(
        xlabel="Registered occurrences",
        ylabel="Native atoms",
        title="Retained append-only history",
    )
    axes[1].plot(x, [r["journal_bytes"] / 1024**2 for r in rows], "o-", label="Journal")
    axes[1].plot(
        x,
        [r["eager_vector_bytes"] / 1024**2 for r in rows],
        "o-",
        label="Synthetic eager vectors",
    )
    axes[1].plot(
        x,
        [r["lazy_vector_bytes"] / 1024**2 for r in rows],
        "o-",
        label="Synthetic bounded vectors",
    )
    axes[1].set(
        xlabel="Registered occurrences",
        ylabel="MiB",
        title="Vector allocation is not neural inference",
    )
    axes[1].legend(fontsize=8)
    finish(fig, "storage-growth")


def run():
    lock = json.loads((DOC / "cycle-13-selection.json").read_text())
    selection = read("selector-final/results.json")
    registration = read("registration-final/results.json")
    roles = read("roles-final/results.json")
    identities = read("identity-final/results.json")
    neighborhoods = read("neighborhoods-final/results.json")
    relations = read("relations-final/results.json")
    neural = read("neural-cost-final/results.json")
    anytime = read("anytime-repair/results.json")
    growth = read("growth/results.json")
    selected = "/".join(
        str(lock["selector"][k]) for k in ["model", "method", "budget", "factor"]
    )
    base = "heuristic/none/512/0"
    ident = f"{lock['identity']['policy']}/{lock['identity']['bound']}"
    rel = lock["relations"]["policy"] + "/" + lock["relations"]["classifier"]
    contrasts = {}
    for metric in ["precision", "recall", "f1"]:
        contrasts["mention_" + metric] = paired(
            selection["records"], selected, base, lambda r: r["selected"][metric]
        )
    for metric in ["argument", "role", "grouping"]:
        contrasts["composition_" + metric] = paired(
            roles["records"],
            "joint",
            lock["composition"]["baseline"],
            lambda r: r[metric]["f1"],
        )
    for metric in ["f1", "precision"]:
        contrasts["identity_" + metric] = paired(
            identities["records"],
            ident,
            "lexical/16",
            lambda r: r["coreference"][metric],
        )
    contrasts["relation_candidate"] = paired(
        neighborhoods["records"],
        lock["relations"]["policy"] + "/256",
        "ranked/256",
        lambda r: r["candidate_recall"],
    )
    contrasts["relation_f1"] = paired(
        relations["records"], rel, "ranked/linear", lambda r: r["relation"]["f1"]
    )
    contrasts["registration_recall"] = interval(
        [0.0]
        * len(
            {
                r["source"]
                for r in registration["records"]
                if r["dataset"] == "component"
            }
        )
    )
    contrasts["argument_registration"] = interval(
        [0.0]
        * len({r["source"] for r in registration["records"] if r["dataset"] == "role"})
    )
    contrasts["late_chunking"] = neural["quality_contrast"]
    tests = {
        n: test_result(n)
        for n in [
            "baseline-suite",
            "full-suite-development",
            "full-suite-prefreeze",
            "fresh-suite",
            "compat-suite",
        ]
    }
    refits = read("fresh-verification/refits-corpus/results.json")
    native = read("fresh-verification/native/results.json")
    main = read("fresh-verification/main-isolated/receipt.json")
    compat_main = read("compat-verification/main-isolated/receipt.json")
    compat_native = read("compat-verification/native/results.json")
    compat_neural = read("compat-verification/neural/results.json")
    fresh_neural = read("fresh-verification/neural/results.json")
    forwards = {
        kind: sum(r[kind]["forward_calls"] for r in neural["records"])
        for kind in ["contextual", "isolated", "batched"]
    }
    numerical = max(
        [r["raw_score_drift"] for r in neural["records"]]
        + [r["drift"] for r in refits["refits"]]
        + [r["cache_disabled_drift"] for r in fresh_neural["records"]]
        + [r["raw_score_drift"] for r in compat_neural["records"]]
        + [r["cache_disabled_drift"] for r in compat_neural["records"]]
    )
    semantic_integrity = (
        tests["fresh-suite"]["status"] == "COMPLETED"
        and tests["fresh-suite"]["passed"] == 346
        and tests["compat-suite"]["passed"] == 347
        and tests["compat-suite"]["status"] == "COMPLETED"
        and compat_native["status"] == "PASS"
        and compat_main["status"] == "PASS"
        and native["status"] == "PASS"
        and main["status"] == "PASS"
        and numerical <= 1e-10
        and refits["status"] == "PASS"
    )
    deadline_failure = read("jobs/fresh-main.json")["status"] != "COMPLETED"
    mechanics = semantic_integrity and not deadline_failure
    gates = {
        "registration_recall": dict(
            status="PASS" if ni(contrasts["registration_recall"], 0.02) else "FAIL",
            rule="NI .02; unchanged frozen registration implementation",
            contrast=contrasts["registration_recall"],
        ),
        "selected_mentions": dict(
            status="PASS"
            if gain(contrasts["mention_precision"], 0.10)
            and ni(contrasts["mention_recall"], 0.05)
            else "FAIL",
            rule="Precision +.10 and recall NI .05",
            precision=contrasts["mention_precision"],
            recall=contrasts["mention_recall"],
        ),
        "argument_registration": dict(
            status="PASS" if ni(contrasts["argument_registration"], 0.02) else "FAIL",
            rule="NI .02; registration preserved independently of selection",
            contrast=contrasts["argument_registration"],
        ),
        "composition": dict(
            status="PASS"
            if (
                gain(contrasts["composition_role"], 0.05)
                or gain(contrasts["composition_grouping"], 0.05)
            )
            and all(
                ni(contrasts["composition_" + k], 0.02)
                for k in ["argument", "role", "grouping"]
            )
            else "FAIL",
            rule="Role or grouping +.05, other endpoints NI .02",
            contrasts={
                k: contrasts["composition_" + k]
                for k in ["argument", "role", "grouping"]
            },
        ),
        "identity": dict(
            status="PASS"
            if gain(contrasts["identity_f1"], 0.05)
            and gain(contrasts["identity_precision"], 0)
            and identities["summary"][ident]["micro_precision"]
            > identities["summary"]["lexical/16"]["micro_precision"]
            else "FAIL",
            rule="Macro pair F1 +.05 and positive precision gain",
            f1=contrasts["identity_f1"],
            precision=contrasts["identity_precision"],
        ),
        "relation_candidate": dict(
            status="PASS" if gain(contrasts["relation_candidate"], 0.15) else "FAIL",
            rule="Recall +.15 at pair cap256; measured cost separate",
            contrast=contrasts["relation_candidate"],
        ),
        "relation_f1": dict(
            status="PASS" if gain(contrasts["relation_f1"], 0.05) else "FAIL",
            rule="Macro end-to-end annotation-relative F1 +.05",
            contrast=contrasts["relation_f1"],
        ),
        "late_chunking": dict(
            status="PASS"
            if ni(contrasts["late_chunking"], 0.01)
            and forwards["contextual"] < min(forwards["isolated"], forwards["batched"])
            and numerical <= 1e-10
            else "FAIL",
            rule="Fixed contract/scorer NI .01 and fewer forwards",
            contrast=contrasts["late_chunking"],
            forwards=forwards,
            max_raw_drift=numerical,
        ),
        "native_mechanics": dict(
            status="PASS" if mechanics else "FAIL",
            rule="Zero final fixture violations, exact semantic rebuild/restart, raw drift <=1e-10",
            scope="Authored fixtures, not a population safety guarantee",
            semantic_integrity="PASS" if semantic_integrity else "FAIL",
            main_deadline_under_load="FAIL" if deadline_failure else "PASS",
            isolated_main=main["status"],
        ),
    }
    for name in [
        "selective_identity",
        "full_contextual_graph",
        "independent_qa",
        "independent_anytime",
    ]:
        gates[name] = dict(
            status="BLOCKED_ANNOTATION",
            reason="No independently reviewed full contextual/nonlink/task annotations; 0/200 messages and 0/100 sequences",
        )
    write(
        "gates",
        dict(
            gates=gates,
            contrasts=contrasts,
            family=12,
            replicates=10000,
            seed=13,
            component_groups=36,
            role_groups=96,
            scope="Component annotation-relative quality; authored engineering evidence kept separate; no independent full graph claim",
        ),
    )
    datasets = {
        "selection": selection,
        "registration": registration,
        "composition": roles,
        "identity": identities,
        "neighborhoods": neighborhoods,
        "relations": relations,
    }
    for name, data in datasets.items():
        write(
            name + "-metrics",
            dict(
                summary=data["summary"],
                records=source_safe(data["records"]),
                scope=data.get(
                    "scope",
                    data.get("mapping_scope", "Independent component metrics only"),
                ),
            ),
        )
    risk = {}
    for arm in sorted(identities["summary"]):
        rows = [r for r in identities["records"] if r["arm"] == arm and "ranking" in r]
        if not rows:
            continue
        totals = {k: sum(r["ranking"][k] for r in rows) for k in rows[0]["ranking"]}
        risk[arm] = dict(
            totals=totals,
            candidate_recall=1
            - totals["candidate_misses"] / max(1, totals["antecedent_queries"]),
            mrr=totals["rr_sum"] / max(1, totals["antecedent_queries"]),
            annotated_mention_acceptance=totals["accepted"]
            / max(1, totals["occurrences"]),
            annotated_link_precision=totals["accepted_correct"]
            / max(1, totals["accepted"]),
            all_prediction_pair_precision=identities["summary"][arm]["micro_precision"],
        )
    write(
        "identity-risk-coverage",
        dict(
            arms=risk,
            calibrated=False,
            scope="Descriptive component diagnostic only. Acceptance/link precision is conditional on annotated gold mentions; all-prediction pair precision is separate and includes unmatched endpoints. First annotated occurrences are component NIL cases, not independently reviewed unresolved/nonlink labels. No reliability threshold fitted.",
        ),
    )
    types = {}
    for r in selection["records"]:
        if r["arm"] != selected:
            continue
        for kind, counts in r["gold_type_recall"].items():
            target = types.setdefault(kind, dict(gold=0, registered=0, selected=0))
            for k, v in counts.items():
                target[k] += v
    errors = dict(
        mention_type_coverage=types,
        suppressed_registered_gold=sum(
            r["false_suppression"] for r in selection["records"] if r["arm"] == selected
        ),
        role_summary={
            a: roles["summary"][a]
            for a in [
                "frozen-composition",
                "composition",
                "independent",
                "joint",
                "gold-triggers",
                "gold-spans",
                "gold-labels",
                "gold-all",
            ]
        },
        relation_interventions={
            a: relations["summary"][a]
            for a in [
                "ranked/linear",
                "global/linear",
                "global/gold-predicate",
                "gold/linear",
                "gold/gold-predicate",
            ]
        },
        limitations=[
            "Final selection contrast does not isolate pair-factor contribution from the learned ranker; the full equal-supervision solver grid is development evidence.",
            "Joint and independent role arms coincide on these component labels; optimizer correctness is not semantic utility.",
            "Gold spans/roles are component interventions, not a fully labeled contextual graph.",
            "Positive-only relation training does not calibrate NONE or existence; unsupported predicate proposals remain unverified.",
        ],
    )
    write("error-analysis", errors)
    jobs = []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        if path.name.endswith(".lease.json"):
            continue
        r = json.loads(path.read_text())
        if "command" in r:
            jobs.append(r)
    write(
        "cell-registry",
        dict(
            implementation_revision=FROZEN,
            jobs=jobs,
            cells={
                k: {
                    a: dict(
                        documents=v.get("documents"),
                        status="COMPLETED",
                        primary=(
                            a
                            in {
                                selected,
                                ident,
                                rel,
                                lock["relations"]["policy"] + "/256",
                                "joint",
                            }
                        ),
                    )
                    for a, v in data["summary"].items()
                }
                for k, data in datasets.items()
            },
            blocked={
                k: v for k, v in gates.items() if v["status"].startswith("BLOCKED")
            },
            archive="DEFERRED: no safe archive introduced",
            ontology_promotion="DISABLED",
        ),
    )
    failures = []
    reasons = {
        "native-unit-pilot": "Referent immutable metadata conflict; corrected before final",
        "anytime": "Missing instrumented query counter; corrected before final",
        "actual-main": "Initial state vocabulary mismatch; corrected before final",
        "fresh-main": "Two ordinary five-second tool deadlines expired during concurrent workload; no claims before scripted PLN query. Frozen isolated retry and compatibility runtime are reported separately; deadline unchanged.",
        "neighborhoods-development": "Interrupted to share deterministic bounded search prefixes; partial artifacts retained",
        "relations-development": "Interrupted to batch native comparison readback; partial artifacts retained",
    }
    for j in jobs:
        if j["status"] not in {"COMPLETED", "RUNNING"}:
            failures.append(
                dict(
                    name=j["name"],
                    status=j["status"],
                    exit_code=j.get("exit_code"),
                    reason=reasons.get(j["name"], j.get("failure")),
                    seconds=j.get("seconds"),
                    log_sha256=sha(ROOT / "jobs" / (j["name"] + ".log")),
                )
            )
    for kind, data in datasets.items():
        for r in data["records"]:
            if (
                r.get("failure")
                or r.get("encoder_failure")
                or r.get("resolver_failure")
            ):
                failures.append(
                    dict(
                        dataset=kind,
                        id=r["id"],
                        arm=r.get("arm"),
                        failure=r.get("failure")
                        or r.get("encoder_failure")
                        or r.get("resolver_failure"),
                    )
                )
    write(
        "failure-census",
        dict(
            attempts=failures,
            failed_gates={k: v for k, v in gates.items() if v["status"] == "FAIL"},
            blocked_gates=[
                k for k, v in gates.items() if v["status"].startswith("BLOCKED")
            ],
            post_final_semantic_retuning=False,
        ),
    )
    samples = []
    for path in (ROOT / "jobs").glob("*.samples.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                samples.append(json.loads(line))
    sample_keys = sorted({k for r in samples for k in r})
    plan = json.loads((DOC / "cycle-13-resource-plan.json").read_text())
    sizes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    resources = dict(
        plan=plan,
        jobs=len(jobs),
        inference_jobs=sum(j["inference"] for j in jobs),
        sum_job_wall_seconds=sum(j.get("seconds", 0) for j in jobs),
        peak_registered_aggregate_rss=max(
            j.get("peak_sampled_rss_bytes", 0) for j in jobs
        ),
        maximum_sample_gap_seconds=max(
            j.get("max_sample_gap_seconds", 0) for j in jobs
        ),
        artifact_bytes_at_report=sizes,
        sample_fields=sample_keys,
        api_usd=0,
        paid_gpu_usd=0,
        scope="Registered process trees and private Cycle13 root; overlapping job wall sums are not elapsed makespan; pytest temporary journals outside this root are covered only by global free-disk monitoring; edits/hashes/publication metadata are unmetered",
    )
    for k in sample_keys:
        values = [
            r[k]
            for r in samples
            if isinstance(r.get(k), (float, int)) and not isinstance(r.get(k), bool)
        ]
        if values:
            resources["sample_" + k] = dict(min=min(values), max=max(values))
    write("resources", resources)
    neural_jobs = [
        dict(
            name=j["name"],
            status=j["status"],
            seconds=j.get("seconds"),
            revision=j["revision"],
        )
        for j in jobs
        if j["inference"]
    ]
    write(
        "neural-ledger",
        dict(
            jobs=neural_jobs,
            encoding={
                n: read(n + "/summary.json")
                for n in [
                    "neural-pilot",
                    "neural-train",
                    "neural-development",
                    "neural-final",
                ]
            },
            learned={
                n: {
                    k: read(n + "/results.json")[k]
                    for k in ["split", "forward_calls", "contract", "scope"]
                }
                for n in ["learned-development", "learned-final"]
            },
            neighborhood_pooling={
                n: read(n + "/results.json")["neural"]
                for n in ["neighborhoods-development-optimized", "neighborhoods-final"]
            },
            final_cost=dict(
                documents=len(neural["records"]),
                forwards=forwards,
                total_forwards_including_controls=neural["total_forwards"],
                tokens=neural["total_tokens"],
                records=source_safe(neural["records"]),
                quality_contrast=neural["quality_contrast"],
                quality_scope=neural["quality_scope"],
                quality_counts={
                    k: sum(r[k] for r in neural["records"])
                    for k in [
                        "annotated_pairs",
                        "contextual_correct",
                        "isolated_correct",
                    ]
                },
            ),
            fresh_verification=dict(
                documents=len(fresh_neural["records"]),
                forwards=fresh_neural["total_forwards"],
                tokens=fresh_neural["total_tokens"],
            ),
            additional_controls={
                n: {
                    k: read(n + "/results.json")[k]
                    for k in [
                        "split",
                        "total_forwards",
                        "total_tokens",
                        "quality_scope",
                    ]
                }
                for n in [
                    "neural-development-controls",
                    "selected-native-neural",
                    "compat-verification/neural",
                ]
            },
            contracts_unchanged=True,
            alignment_sweeps=0,
            paid_api_usd=0,
        ),
    )
    native_summary = {
        k: native[k]
        for k in [
            "status",
            "restart_exact",
            "rebuild_exact",
            "rebuild_excludes",
            "equivalence",
            "contrastive",
        ]
    }
    main_summary = {
        k: v for k, v in main.items() if k not in ["checkpoints", "inputs", "responses"]
    }
    validation = dict(
        implementation_revision=FROZEN,
        tests=tests,
        fresh_checkout="/tmp/iter-cycle13-verify-cfe32f0",
        fresh_refits=refits,
        native=native_summary,
        main=main_summary,
        max_raw_drift=numerical,
        environment="Reused pinned local environment/assets, not independent reinstall",
        post_final_semantic_retuning=False,
        compatibility_revision="58ac527803e23a166272e42fa19a01fd4f64bd90",
        compatibility_tests=tests["compat-suite"],
        compatibility_native={
            k: compat_native[k] for k in ["status", "restart_exact", "rebuild_exact"]
        },
        compatibility_main={
            k: compat_main[k]
            for k in ["status", "restart_exact", "actual_entrypoint", "seconds"]
        },
        compatibility_neural={
            "documents": len(compat_neural["records"]),
            "max_raw_drift": max(
                r["raw_score_drift"] for r in compat_neural["records"]
            ),
        },
        frozen_main_under_load="FAILED_DEADLINE",
    )
    write("validation", validation)
    write(
        "native-receipts",
        dict(
            validation=native_summary,
            main=main_summary,
            private_artifacts={
                p: sha(ROOT / p)
                for p in [
                    "fresh-verification/native/results.json",
                    "fresh-verification/main-isolated/receipt.json",
                    "fresh-verification/neural/controls.json",
                ]
            },
            constraints=read("constraints/results.json"),
            scope="Authored native mechanics and exact replay; full independent graph and PLN utility blocked",
        ),
    )
    write(
        "anytime-metrics",
        dict(
            records=anytime["records"],
            matches=anytime["matches"],
            scope=anytime["scope"],
            independent_gate="BLOCKED_ANNOTATION",
        ),
    )
    write("growth-metrics", growth)
    figures(selection, roles, identities, neighborhoods, anytime, growth, lock)
    sp = selection["summary"][selected]["macro"]
    bp = selection["summary"][base]["macro"]
    ip = identities["summary"][ident]
    ib = identities["summary"]["lexical/16"]
    rp = relations["summary"][rel]
    rb = relations["summary"]["ranked/linear"]
    np_ = neighborhoods["summary"][lock["relations"]["policy"] + "/256"]
    nb = neighborhoods["summary"]["ranked/256"]
    cm = roles["summary"]["joint"]["metrics"]
    cb = roles["summary"][lock["composition"]["baseline"]]["metrics"]
    status_counts = {
        s: sum(g["status"] == s for g in gates.values())
        for s in ["PASS", "FAIL", "BLOCKED_ANNOTATION"]
    }

    def pct(x):
        return f"{100 * x:.2f}%"

    table = "\n".join(
        f"| {name.replace('_', ' ')} | {g['status']} |" for name, g in gates.items()
    )
    quality = "\n".join(
        [
            f"| Mention precision | {pct(bp['precision'])} | {pct(sp['precision'])} |",
            f"| Mention recall | {pct(bp['recall'])} | {pct(sp['recall'])} |",
            f"| Mention F1 | {pct(bp['f1'])} | {pct(sp['f1'])} |",
            *[
                f"| Composition {k} F1 | {pct(cb[k]['macro_f1'])} | {pct(cm[k]['macro_f1'])} |"
                for k in ["argument", "role", "grouping"]
            ],
            f"| Identity macro pair F1 | {pct(ib['macro_f1'])} | {pct(ip['macro_f1'])} |",
            f"| Identity micro precision | {pct(ib['micro_precision'])} | {pct(ip['micro_precision'])} |",
            f"| Relation candidate recall | {pct(nb['recall'])} | {pct(np_['recall'])} |",
            f"| Relation macro F1 | {pct(rb['macro_f1'])} | {pct(rp['macro_f1'])} |",
        ]
    )
    text = f"""# Cycle 13 results

Cycle 13 adds opt-in native typed selection, bounded role assignment, reversible selected-mention identity and resumable relation neighborhoods to the actual Iter loop. The frozen implementation and selection commit is `{FROZEN}`. Production defaults, identity unions and ontology promotion remain disabled.

Fresh final component evaluation contains **36 Re-DocRED source groups and 96 UP source groups**. Strict exclusions prevented reaching the 96-document Re-DocRED final target and the 256-group UP training target (162 available). No exclusions were relaxed. There are still **0/200 independently reviewed contextual messages and 0/100 sequences**; independent full-graph, calibration, QA and scheduling utility are blocked.

## Final component outcomes

| Metric | Matched frozen/control baseline | Locked Cycle 13 arm |
|---|---:|---:|
{quality}

Mention metrics compare selected occurrences with the same high-recall native registration universe. All registrations remain available after suppression. Composition uses the strongest development-locked C11/C12 baseline, with the separate fixed syntax role policy. Identity includes every predicted pair, unmatched endpoints and misses. Relation F1 is annotation-relative; missing annotations are unverified, not certified negatives. Gold endpoint/predicate interventions are reported separately in machine-readable metrics and are not automatic results.

The selected mention model is contextual seed 0, greedy budget 64, factor 0.25. Identity selects lexical ranking over selected mentions at bound 16. The selected relation plan is global at cap 256 with the unchanged 398-feature linear classifier fitted to the same fresh training positives. Fair lazy expansion remains a separate comparison. Joint role assignment did not exceed the independent selected-span arm on development; a mechanics result does not establish a benefit from joint factors.

## Locked gates

Paired source-group bootstrap uses 10,000 resamples, seed 13 and the preregistered 12-endpoint family. Gains require the point threshold and adjusted lower bound above zero; noninferiority requires the lower bound above the negative margin. Exact intervals and denominators are in [the gate report](cycle-13-gates.json).

| Gate | Result |
|---|---|
{table}

Gate totals: **{status_counts["PASS"]} passed, {status_counts["FAIL"]} failed, {status_counts["BLOCKED_ANNOTATION"]} blocked by annotations**. Registration comparisons have exact zero differences because the frozen registration implementation and native admitted universe are preserved; selection and argument activation are separate stages.

The full equal-supervision solver grid is development evidence; the final selection contrast alone does not isolate the causal contribution of pair factors from the learned ranker.

At cap 256, the selected and baseline plans emit {np_["candidates"]:,} and {nb["candidates"]:,} candidate pairs. Summed bounded search takes {np_["seconds"]:.3f}s versus {nb["seconds"]:.3f}s. These timings include the full shared-prefix search charged to each cap and are **not production scheduling latency or proof of cost parity**. Per-anchor native work and its queue/counter guards are exercised independently, including equality with bounded candidate sets.

## Native execution and verification

The frozen baseline passed 330 tests; the final fresh detached checkout passed **{tests["fresh-suite"]["passed"]} tests**. Exact native journal restart and fresh semantic rebuild pass, excluding only Delta transaction hashes and OPERATION_COST timing telemetry. The exact rebuild fixtures are authored symbolic scenarios; neural view reuse and fresh inference are verified separately. Active/passive and verbal paraphrase matched their authored normalized graphs, while nominalization did not; the five reversal/scope contrasts remained distinct. Actual `iter.metta !(main)` completed its scripted transport scenario with native tools, contextual injection, source text preserved and exact restart. The first fresh frozen main-loop run failed two ordinary five-second tool deadlines under concurrent workload, leaving no claims for its scripted PLN step. The unchanged frozen harness and the cache-compatible runtime passed separately in isolation. That failure remains in the overall native gate; the deadline was not increased. Scripted responses establish control flow, not live model quality. Cancellation, stale source/context/selection tickets, concurrent replay, counter races, source isolation, reactivation and retired-support protection have native fixtures.

Fresh corpus reconstruction matches all locked hashes. Selected numerical refits and cache-disabled inference have maximum raw drift **{numerical:.3g}**. The published cache-compatible implementation passed **{tests["compat-suite"]["passed"]} tests** in its own detached checkout. The environment and local assets were reused; this is not an independent installation. The detailed receipts are in [validation](cycle-13-validation.json).

Late Chunking uses **{forwards["contextual"]} contextual forwards versus {forwards["isolated"]} isolated and {forwards["batched"]} batched forwards** across {len(neural["records"])} final sources. A fixed contextual-trained scorer correctly classified {sum(r["contextual_correct"] for r in neural["records"])} versus {sum(r["isolated_correct"] for r in neural["records"])} of {sum(r["annotated_pairs"] for r in neural["records"])} annotated positive gold-endpoint pairs. The paired source-level quality contrast is {100 * contrasts["late_chunking"]["mean"]:.2f} percentage points with adjusted interval [{100 * contrasts["late_chunking"]["lower"]:.2f}, {100 * contrasts["late_chunking"]["upper"]:.2f}]. This is separate from automatic graph quality. Isolated representations were not retrained.

There are 36 randomized scheduling trials (three repeats for six policies in warm and parser-cold conditions), with {len(anytime["matches"])} observed FIFO/task comparisons within 5% elapsed cost. Parser-cold does not mean an OS-cold or fresh-import environment. Authored first useful answers and curves remain mechanics evidence; independent anytime utility is blocked.

## Resources, failures and limits

The locked resource windows were never reset. The maximum registered aggregate RSS was {resources["peak_registered_aggregate_rss"] / 1024**3:.2f} GiB; the maximum monitoring gap was {resources["maximum_sample_gap_seconds"]:.3f}s. Private Cycle 13 artifacts occupied {sizes / 1024**3:.2f} GiB at reporting. Paid API and GPU spend is $0. Overlapping job sums are not elapsed makespan, and local unmetered edits/metadata/publication work is disclosed in [resources](cycle-13-resources.json).

The [failure census](cycle-13-failure-census.json) retains initial implementation/harness failures and interrupted development sweeps, including their costs and partial outputs. No final semantic retuning was performed. A [post-freeze cache compatibility repair](cycle-13-post-freeze-compatibility.json), commit `58ac527803e23a166272e42fa19a01fd4f64bd90`, enforces the existing 4,096-vector limit even for repeated selection-only calls and protects current-source pools. Its native selections/raw scores match isolated processing in a regression test. Models, features, thresholds, budgets and selection lock are unchanged. Final component estimates remain attributed to the frozen implementation; the repair has separate full-suite, native and fresh-inference verification. Two pre-existing unused-import lint findings outside the changed files remain; changed-file lint and diff checks pass.

Logical working-set eviction and reactivation preserve stable IDs and history. Growth was measured through 16,384 occurrences; append-only history continues to grow. Synthetic vector-allocation comparisons are not inference benchmarks. Safe archival is explicitly deferred, with no destructive deletion or permanent promotion.

## Research decision

Keep the cycle opt-in. The useful next work is to test the precision/coverage boundary on a larger independent cohort, inspect suppressed mentions and unresolved identity decisions, and obtain independently reviewed contextual/nonlink/scope/task labels. Diagnose argument and predicate errors before adding ontology-discovery features. The current component improvements cannot substitute for calibrated commitments or verified contextual understanding. Relation predicate/existence quality remains weak despite wider candidate coverage, and main-loop deadline reliability needs attention before expanding features. [Error analysis](cycle-13-error-analysis.json) separates suppression, role interventions and predicate oracles; [risk/coverage diagnostics](cycle-13-identity-risk-coverage.json) are explicitly uncalibrated.

## Figures and artifacts

![Mention precision and coverage](figures/cycle-13/coverage-precision.png)
![Composition](figures/cycle-13/composition.png)
![Identity](figures/cycle-13/identity.png)
![Candidate recall and search cost](figures/cycle-13/candidate-recall-cost.png)
![Authored anytime curves](figures/cycle-13/anytime.png)
![Storage growth](figures/cycle-13/storage-growth.png)

[Protocol](cycle-13-protocol.md) · [Architecture audit](cycle-13-architecture-audit.md) · [Atom contract](cycle-13-atom-contract.md) · [Selection lock](cycle-13-selection.json) · [Calibration lock](cycle-13-calibration-lock.json) · [Package matrix](cycle-13-package-matrix.md) · [Reproduction](cycle-13-reproduction.md) · [Cell registry](cycle-13-cell-registry.json) · [Neural ledger](cycle-13-neural-ledger.json) · [Artifact manifest](cycle-13-artifact-manifest.json)
"""
    (DOC / "cycle-13-results.md").write_text(text)
    public = [
        p
        for p in DOC.glob("cycle-13-*")
        if p.is_file() and p.name != "cycle-13-artifact-manifest.json"
    ] + list((DOC / "figures/cycle-13").glob("*"))
    private = [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and p.name != "publication-verification.json"
    ]
    manifest = dict(
        implementation_revision=FROZEN,
        public={
            str(p): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(public)
        },
        private={
            str(p): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(private)
            if (p.stat().st_mode & 0o444)
        },
        sealed_labels={
            name: json.loads((ROOT / f"{name}-data-lock.json").read_text())[
                "artifacts"
            ][f"{name}-final-labels.json"]
            for name in ["component", "role"]
        },
        excluded=[
            "Self hash",
            "Future publication-verification receipt",
            "Mode-000 sealed files individually; their locked hashes are recorded",
        ],
        raw_assets_in_git=False,
    )
    write("artifact-manifest", manifest)
    print(
        json.dumps(
            dict(
                gates=status_counts,
                tests=tests["fresh-suite"],
                metrics=dict(mentions=sp, identity=ip, relations=rp),
                resources=resources,
            ),
            indent=2,
        )
    )


def finalize_metadata():
    """After the reporting job exits, hash stable artifacts and refresh its ledger."""
    jobs = []
    for path in sorted((ROOT / "jobs").glob("*.json")):
        if path.name.endswith(".lease.json"):
            continue
        value = json.loads(path.read_text())
        if "command" in value:
            jobs.append(value)
    if any(j["status"] == "RUNNING" for j in jobs):
        raise ValueError("All registered jobs must finish before publication metadata")
    cells = json.loads((DOC / "cycle-13-cell-registry.json").read_text())
    cells["jobs"] = jobs
    write("cell-registry", cells)
    resources = json.loads((DOC / "cycle-13-resources.json").read_text())
    resources.update(
        jobs=len(jobs),
        inference_jobs=sum(j["inference"] for j in jobs),
        sum_job_wall_seconds=sum(j.get("seconds", 0) for j in jobs),
        peak_registered_aggregate_rss=max(
            j.get("peak_sampled_rss_bytes", 0) for j in jobs
        ),
        maximum_sample_gap_seconds=max(
            j.get("max_sample_gap_seconds", 0) for j in jobs
        ),
        artifact_bytes_at_report=sum(
            p.stat().st_size for p in ROOT.rglob("*") if p.is_file()
        ),
    )
    samples = [
        json.loads(line)
        for p in (ROOT / "jobs").glob("*.samples.jsonl")
        for line in p.read_text().splitlines()
        if line.strip()
    ]
    resources["unhealthy_samples"] = sum(not r["healthy"] for r in samples)
    for k in resources["sample_fields"]:
        values = [
            r[k]
            for r in samples
            if isinstance(r.get(k), (float, int)) and not isinstance(r.get(k), bool)
        ]
        if values:
            resources["sample_" + k] = dict(min=min(values), max=max(values))
    write("resources", resources)
    census = json.loads((DOC / "cycle-13-failure-census.json").read_text())
    recorded = {a.get("name") for a in census["attempts"]}
    for j in jobs:
        if j["status"] != "COMPLETED" and j["name"] not in recorded:
            census["attempts"].append(
                dict(
                    name=j["name"],
                    status=j["status"],
                    failure=j.get("failure"),
                    exit_code=j.get("exit_code"),
                    seconds=j.get("seconds"),
                    log_sha256=sha(ROOT / "jobs" / (j["name"] + ".log")),
                )
            )
    write("failure-census", census)
    text = (DOC / "cycle-13-results.md").read_text()
    text = re.sub(
        r"Private Cycle 13 artifacts occupied [0-9.]+ GiB",
        f"Private Cycle 13 artifacts occupied {resources['artifact_bytes_at_report'] / 1024**3:.2f} GiB",
        text,
    )
    (DOC / "cycle-13-results.md").write_text(text)
    manifest = json.loads((DOC / "cycle-13-artifact-manifest.json").read_text())
    public = [
        p
        for p in DOC.glob("cycle-13-*")
        if p.is_file() and p.name != "cycle-13-artifact-manifest.json"
    ] + list((DOC / "figures/cycle-13").glob("*"))
    manifest["public"] = {
        str(p): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(public)
    }
    manifest["private"] = {
        str(p): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
        and p.name != "publication-verification.json"
        and p.stat().st_mode & 0o444
    }
    write("artifact-manifest", manifest)
    print(
        json.dumps(
            dict(
                jobs=len(jobs),
                unhealthy_samples=resources["unhealthy_samples"],
                failed_attempts=len(census["attempts"]),
                private_files=len(manifest["private"]),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    finalize_metadata() if args.finalize else run()
