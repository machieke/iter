"""Freeze development choices, runtime timing and source/model identities pre-final."""

import json
import random
from pathlib import Path
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle14_runtime import REPO, ROOT
from perception.integrated_profile import load_profile
from .cycle14_runtime import configuration


def run():
    doc = REPO / "docs/semantic-perception"
    role = json.loads((doc / "cycle-14-role-development.json").read_text())
    relation = json.loads((doc / "cycle-14-relation-development.json").read_text())
    role_name = role["model"] + "/" + role["assignment"]
    rref = role["summary"]["reference"]["metrics"]
    rnew = role["summary"][role_name]["metrics"]
    pref = relation["summary"]["reference/automatic"]["macro_f1"]
    pnew = relation["summary"][relation["model"] + "/automatic"]["macro_f1"]
    contrasts = {
        "reference": (rref["role"]["macro_f1"], rref["grouping"]["macro_f1"], pref, 0),
        "role-only": (rnew["role"]["macro_f1"], rnew["grouping"]["macro_f1"], pref, -1),
        "relation-only": (
            rref["role"]["macro_f1"],
            rref["grouping"]["macro_f1"],
            pnew,
            -1,
        ),
    }
    primary = max(["role-only", "relation-only"], key=lambda k: contrasts[k])
    operational = max(contrasts, key=lambda k: contrasts[k])
    # Runtime pilots measure the preregistered integrated reference. A superior new
    # operational profile would require its own development pilots before freezing.
    if operational != "reference":
        raise ValueError(
            "New operational winner needs actual-main pilots before runtime lock"
        )
    both = rnew["role"]["macro_f1"] > rref["role"]["macro_f1"] and pnew > pref
    assert not both, "Combined arm requires explicit development admission"
    order = []
    for load in ["idle", "loaded"]:
        for i, scenario in enumerate(
            ["ordinary", "multiturn", "correction", "restart"]
        ):
            for repeat in range(3):
                order.append(
                    dict(
                        id=f"{load}-{scenario}-{repeat}",
                        load=load,
                        scenario=scenario,
                        warm=bool((i + repeat) % 2),
                        repeat=repeat,
                    )
                )
    random.Random(14).shuffle(order)
    pilots = [
        "main-pilot-idle",
        "main-pilot-loaded-correction",
        "main-pilot-inflight",
        "main-pilot-restart",
        "main-pilot-recovery-bounded-lease",
        "main-pilot-final-warm-correction",
    ]
    receipts = {
        name: json.loads((ROOT / name / "results.json").read_text())
        for name in pilots
        if (ROOT / name / "results.json").exists()
    }
    runtime = dict(
        schema_version=1,
        profile="cycle-14-integrated-reference.json",
        profile_id=load_profile(configuration(ROOT))["id"],
        order=order,
        seed=14,
        runs_per_load=12,
        warm_per_load=6,
        batch_seconds=240,
        ordinary_tool_deadline_seconds=5,
        inner_tool_budget_seconds=4,
        context_aggregate_seconds=1.5,
        worker_slice_seconds=20,
        worker_operations=32,
        lease_seconds=30,
        available_cpus=list(range(8)),
        runtime_affinity=[4, 5, 6, 7],
        other_research_affinity=[0, 1, 2, 3],
        inference_threads=2,
        loaded_cpu_processes=2,
        background_seconds_bound=300,
        trial_concurrency=1,
        queue_limit=64,
        message_characters_limit=12000,
        fixture_message_characters=[56, 50, 1226],
        chronology="Initial channel ingestion; second turn becomes available after first model request; restart at first model request; same-conversation FIFO",
        caches="Fresh worker/model/parser each trial; warm trials complete a separate same-text job and reuse token states. Shared native view assets explicitly reused. OS cache uncontrolled.",
        expected="Ordinary/restart main-1 done; multiturn both done; correction main-1 cancelled during running phase and main-2 done; warmup done when present. Exact predicate query and source checks, zero unresolved normal jobs.",
        admission_profile="At most one warmup context and one main context, one or two chronological main messages. Explicit fault/admission tests are outside normal matrix.",
        pilot_receipts=receipts,
        forecast=dict(
            cells=24,
            max_trial_seconds=240,
            maximum_total_seconds=5760,
            expected_seconds=2400,
            new_artifacts_gib=0.4,
        ),
        timing_decision="240s finite batch includes worker/model/parser startup, full warmup, actual main and drain. Chosen pre-final from measured largest warmup plus ordinary-loop cost; outer ordinary tools remain 5s. No post-final timing changes.",
    )
    save(doc / "cycle-14-runtime-lock.json", runtime)
    calibration = dict(
        status="BLOCKED_ANNOTATION",
        reviewed_messages=0,
        reviewed_sequences=0,
        role=dict(
            attachment_margin=0,
            max_heads_per_frame=32,
            max_attachments_per_frame=8,
            calibrated=False,
        ),
        relation=dict(
            max_predicates=2,
            min_raw_margin=0,
            empty="UNKNOWN_ABSTAIN",
            calibrated_existence=False,
            absent_label="UNKNOWN",
        ),
        independent_commitment=dict(
            precision_lower_bound=0.8,
            coverage=0.2,
            confidence=0.95,
            unit="source/dialogue",
            threshold_selection="calibration/development only",
            status="BLOCKED_ANNOTATION",
        ),
    )
    save(doc / "cycle-14-calibration-lock.json", calibration)
    fits = {
        k: json.loads((ROOT / k / "fits.json").read_text())
        for k in ["role-fits", "relation-fits"]
    }
    save(doc / "cycle-14-model-lock.json", fits)
    paths = []
    for folder, pattern in [
        ("perception", "*.py"),
        ("experiments/semantic", "*.py"),
        ("experiments/semantic", "*.pl"),
        ("tests", "*.py"),
    ]:
        paths.extend(REPO.glob(folder + "/" + pattern))
    paths.extend(
        REPO / p
        for p in [
            "utils.py",
            "utils.metta",
            "iter.metta",
            "tools/semantic_atoms.py",
            "transformations/semantic.py",
            "tests/test_semantic_cycle14.py",
        ]
    )
    paths.extend(
        doc / f"cycle-14-{n}"
        for n in [
            "protocol.md",
            "runtime-lock.json",
            "calibration-lock.json",
            "model-lock.json",
            "encoder-lock.json",
            "integrated-reference.json",
            "component-data-lock.json",
            "role-data-lock.json",
        ]
    )
    models = [
        Path(v["path"]) for table in fits.values() for v in table["fits"].values()
    ]
    models.extend(
        Path(".semantic/cycle-13") / name
        for name in ["selector-fits/context-0.npz", "relation-fits/linear.npz"]
    )
    models.extend(
        [
            ROOT / "role-train-encoding/features.npz",
            ROOT / "role-train-encoding/labels.json",
            Path(".semantic/cycle-13/relation-fits/training-features.npz"),
            Path(".semantic/cycle-13/relation-fits/training-labels.json"),
        ]
    )
    sources = {str(p.relative_to(REPO)): sha(p) for p in paths}
    sources.update(
        {str(p.relative_to(REPO) if p.is_absolute() else p): sha(p) for p in models}
    )
    selection = dict(
        schema_version=1,
        base="b943f1379880fb32105060ecd572a5e41ac2e152",
        historical_component_revision="cfe32f08e416c0a25f2dcbb25f991e5605c3c864",
        role=dict(model=role["model"], assignment=role["assignment"], primary_seed=0),
        relation=dict(model=relation["model"], primary_seed=0),
        combined="NOT_ADMITTED_DEVELOPMENT",
        primary_treatment=primary,
        operational_profile=operational,
        development_vectors=contrasts,
        selection_rule="Lexicographic development role F1, grouping F1, relation F1, fewer changed stages. Primary research treatment chosen among new arms; reference also eligible for operational retention.",
        final_role_arms=[
            "reference",
            role["model"] + "/independent",
            role["model"] + "/joint",
        ],
        component_arms=["reference", "role-only", "relation-only"],
        fresh_role_groups=54,
        fresh_component_groups=0,
        component_scope="36 exposed Cycle13 final groups are regression only",
        source_hashes=sources,
    )
    save(doc / "cycle-14-selection.json", selection)
    print(
        json.dumps({k: v for k, v in selection.items() if k != "source_hashes"}),
        flush=True,
    )


if __name__ == "__main__":
    run()
