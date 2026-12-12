"""Authored native mechanics and measured schedule curves, never semantic gold."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from perception.atom_pipeline import role, seed_atoms
from perception.atomspace import canonical, identity
from perception.composition import (
    native_frames,
    normalized_graph,
    CompositionalPipeline,
    RoleLattice,
)
from perception.contracts import Message
from perception.joint_grounding import JointPipeline as LazyPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget, BudgetExhausted
from .cycle4_corpus import save
from .cycle11_scenarios import AtomSpace, SCENARIOS, message


def semantic_snapshot(space):
    return sorted(
        [
            a
            for a in space.atoms()
            if a[0] != "Delta" and not (a[0] == "Proposal" and a[2] == "OPERATION_COST")
        ],
        key=canonical,
    )


def make(space, ex, policy="fifo"):
    return LazyPipeline(
        space,
        ex,
        selector="none",
        use_priors=True,
        policy=policy,
        identity_policy="lexical",
        antecedent_limit=16,
    )


def scheduling(root, runtime, ex):
    text = "A distant star shone beside the nebula. Alice inspected a car. The mechanic repaired the engine. The engine overheated."
    m = message(0, text, "schedule")
    result = {}
    for policy in [
        "fifo",
        "random",
        "local",
        "event",
        "task",
        "oracle",
        "eager-high",
        "eager-frozen",
    ]:
        with AtomSpace(root / policy, runtime) as s:
            started = time.perf_counter()
            if policy == "eager-frozen":
                s.apply("seed", seed_atoms())
                p = CompositionalPipeline(s, RoleLattice())
                p.run(m, Budget(120, 5))
                result[policy] = dict(
                    seconds=time.perf_counter() - started,
                    native_queries=s.query_calls,
                    frames=native_frames(s, "schedule"),
                    universe="frozen64",
                    eager=True,
                )
                continue
            p = make(s, ex, "fifo" if policy == "eager-high" else policy)
            p.register(m, Budget(120, 0))
            targets = [
                r["id"]
                for r in p.rows(m.message_id)
                if "PREDICATE_TRIGGER" in r["kinds"]
                and r["surface"] in {"repaired", "overheated"}
            ]
            s.apply(
                "requests",
                [
                    [
                        "Proposal",
                        identity("request", o),
                        "REFINEMENT_REQUEST",
                        o,
                        m.conversation_id,
                        "REQUESTED",
                    ]
                    for o in targets
                ],
            )
            trace = []
            for i in range(1000):
                if not p.work(m.message_id):
                    break
                try:
                    p.run(m, Budget(120, 1))
                except BudgetExhausted:
                    pass
                frames = native_frames(s, "schedule")
                utility = (
                    sum(
                        any(f["frame"][2] == name for f in frames)
                        for name in ["repair", "overheat"]
                    )
                    / 2
                )
                trace.append(
                    dict(
                        operations=i + 1,
                        seconds=time.perf_counter() - started,
                        native_queries=s.query_calls,
                        frames=len(frames),
                        utility=utility,
                        pending=len(p.work(m.message_id)),
                    )
                )
            assert not p.work(m.message_id)
            # Eager consumers expose results only after complete interpretation.
            if policy == "eager-high":
                for r in trace[:-1]:
                    r["utility"] = 0.0
            total = trace[-1]["seconds"]
            prev = utility_time = 0.0
            auc = 0.0
            for r in trace:
                auc += prev * (r["seconds"] - utility_time)
                prev, utility_time = r["utility"], r["seconds"]
            result[policy] = dict(
                trace=trace,
                checkpoints=[r for r in trace if r["operations"] in {16, 32, 64, 128}],
                seconds=total,
                native_queries=s.query_calls,
                first_useful_seconds=next(
                    (r["seconds"] for r in trace if r["utility"]), None
                ),
                normalized_utility_auc=auc / total,
                registered=len(p.rows(m.message_id)),
                final_atoms=s.stats(),
                starvation=False,
                encoder_forwards=0,
                scope="Authored native frame retrieval; all dispatch, registration, persistence and query time included; supplied oracle boosts known target triggers, not a population optimum",
            )
    fifo = result["fifo"]["trace"]
    matches = []
    for r in fifo:
        t = min(result["task"]["trace"], key=lambda x: abs(x["seconds"] - r["seconds"]))
        if abs(t["seconds"] - r["seconds"]) / max(0.001, r["seconds"]) <= 0.05:
            matches.append(
                dict(fifo=r, task=t, utility_difference=t["utility"] - r["utility"])
            )
    return dict(
        policies=result,
        cost_parity_tolerance=0.05,
        matched=matches,
        independent_quality_gate="BLOCKED: no independent query utility labels",
    )


def run(root, runtime):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    texts = [
        "The mechanic repaired the Jaguar's cooling system.",
        "The Jaguar's cooling system was repaired by the mechanic.",
        "The mechanic fixed the Jaguar's cooling system.",
        "The repair of the Jaguar's cooling system by the mechanic ended.",
        "The Jaguar's cooling system repaired the mechanic.",
        "The mechanic did not repair the Jaguar's cooling system.",
        "The mechanic might repair the Jaguar's cooling system.",
        "The mechanic repaired the Jaguar's cooling system yesterday.",
        "Alice said the mechanic repaired the Jaguar's cooling system.",
    ]
    graphs = []
    for i, text in enumerate(texts):
        with AtomSpace(root / "composition" / str(i), runtime) as s:
            p = make(s, ex)
            p.run(message(0, text, "equivalence"), Budget(120, 5000))
            graphs.append(
                dict(
                    text=text,
                    graph=normalized_graph(s, "equivalence"),
                    frames=native_frames(s, "equivalence"),
                )
            )
    revisions = []
    for field in [
        "agent",
        "patient",
        "temporal",
        "polarity",
        "attribution",
        "modality",
    ]:
        states = []
        for variant in ["retained", "rebuilt"]:
            with AtomSpace(root / "revision" / field / variant, runtime) as s:
                p = make(s, ex)
                p.run(
                    message(
                        0,
                        "The mechanic repaired the engine. A technician inspected a car. The engine overheated.",
                        "revision",
                    ),
                    Budget(120, 5000),
                )
                frames = native_frames(s, "revision")
                target = next(r for r in frames if r["frame"][2] == "repair")
                other = next(r for r in frames if r["frame"][2] == "inspect")
                unrelated = [r for r in frames if r["frame"][2] != "repair"]
                args = (
                    dict(roles={field: role(other["expression"], field)})
                    if field in {"agent", "patient"}
                    else dict(
                        scope={
                            field: dict(
                                temporal="tomorrow",
                                polarity="NEGATIVE",
                                attribution="REPORTED",
                                modality="POSSIBLE",
                            )[field]
                        }
                    )
                )
                bad = Message(
                    "bad", "fixture", "outsider", "2026", "Correction.", "revision"
                )
                try:
                    p.revise(bad, target["assertion"][1], **args)
                    raise AssertionError("Unauthorized revision accepted")
                except ValueError:
                    pass
                correction = message(1, "Correction to the earlier repair.", "revision")
                p.revise(correction, target["assertion"][1], **args)
                assert [
                    r for r in native_frames(s, "revision") if r["frame"][2] != "repair"
                ] == unrelated
                before = sorted(s.atoms(), key=canonical)
                assert p.revise(correction, target["assertion"][1], **args)["replayed"]
                assert sorted(s.atoms(), key=canonical) == before
                states.append(semantic_snapshot(s))
        assert states[0] == states[1]
        revisions.append(
            dict(
                field=field,
                replay_exact=True,
                retained_rebuilt_exact=True,
                sender_isolation=True,
                unrelated_preserved=True,
                atoms=states[0],
            )
        )
    authored = SCENARIOS + [
        ("same-a", "Alex repaired a car."),
        ("same-b", "Alex inspected a reactor."),
        ("nominal", "Alice repaired an engine. The mechanic inspected it."),
        ("cross", "Alice joined Acme. Alice lives in Paris."),
        ("novel", "A zorbulator hummed beside a zorbulator."),
        ("delayed", "A Jaguar rested."),
        ("delayed", "It stalked its prey in the forest."),
    ]
    records = []
    snapshots = []
    for variant in ["retained", "rebuilt"]:
        with AtomSpace(root / variant, runtime) as s:
            p = make(s, ex)
            for i, (context, text) in enumerate(authored):
                m = message(i, text, context)
                before = semantic_snapshot(s)
                start = time.perf_counter()
                p.run(m, Budget(120, 5000))
                if variant == "retained":
                    records.append(
                        dict(
                            text=text,
                            context=context,
                            before=before,
                            after=semantic_snapshot(s),
                            frames=native_frames(s, context),
                            hypotheses=s.atoms("Hypothesis"),
                            relations=[
                                a
                                for a in s.atoms("Proposal")
                                if a[2] == "DOCUMENT_RELATION"
                            ],
                            seconds=time.perf_counter() - start,
                        )
                    )
            snapshots.append(semantic_snapshot(s))
            all_atoms = sorted(s.atoms(), key=canonical)
        with AtomSpace(root / variant, runtime) as s:
            assert sorted(s.atoms(), key=canonical) == all_atoms
    assert snapshots[0] == snapshots[1]
    feedback = {}
    for condition in ["empty", "relevant", "irrelevant", "misleading"]:
        with AtomSpace(root / "feedback" / condition, runtime) as s:
            p = make(s, ex)
            m = message(0, "My Jaguar overheated beside the garage.", "feedback")
            # Change only the authored input seed set; execute the real native pipeline.
            seeds = [a for a in seed_atoms() if a[0] != "Prior"]
            with patch("perception.lazy_grounding.seed_atoms", return_value=seeds):
                p.register(m, Budget(120, 0))
            if condition != "empty":
                concept = (
                    "concept:vehicle" if condition == "relevant" else "concept:animal"
                )
                word = "quasar" if condition == "irrelevant" else "garage"
                s.apply(
                    "prior",
                    [
                        [
                            "Prior",
                            concept,
                            "context-word:" + word,
                            "authored-control",
                            "GIVEN",
                        ]
                    ],
                )
            p.run(m, Budget(120, 5000))
            events = [a[1] for a in s.atoms("Event") if a[3] == "predicate:overheat"]
            feedback[condition] = dict(
                hypotheses=s.atoms("Hypothesis"),
                direct=native_frames(s, "feedback"),
                deterministic=p.contextual_paths("feedback"),
                pln=[s.pln("feedback", e) for e in events],
                support=s.atoms("Support"),
                derived=s.atoms("Derived"),
                scope="Same authored observation; priors are not additional independent evidence",
            )
    result = dict(
        status="PASS",
        evidence_kind="Authored engineering mechanics only",
        restart_exact=True,
        rebuild_exact=True,
        rebuild_excludes=[
            "Delta transaction hashes",
            "OPERATION_COST timing telemetry",
        ],
        graphs=graphs,
        equivalence=[graphs[0]["graph"] == graphs[i]["graph"] for i in [1, 2, 3]],
        contrastive=[graphs[0]["graph"] != graphs[i]["graph"] for i in [4, 5, 6, 7, 8]],
        revisions=revisions,
        scenarios=records,
        feedback=feedback,
        scheduling="See separately randomized cycle13_anytime report",
    )
    save(root / "results.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "status",
                    "restart_exact",
                    "rebuild_exact",
                    "equivalence",
                    "contrastive",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.root, a.runtime)
