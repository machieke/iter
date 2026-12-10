"""Publish authored executable scenarios, actual deltas, revision and scheduler costs."""

import argparse
import json
import time
from pathlib import Path

from perception.atom_lattice import LatticeExtractor
from perception.atom_pipeline import seed_atoms
from perception.contextual import ContextPipeline as AtomPipeline, RankedLattice
from perception.atom_worker import claim_priority, defer
from perception.atomspace import AtomSpace, canonical
from perception.contracts import Message
from perception.scheduling import Budget, BudgetExhausted
from perception.storage import SQLiteStore
from .cycle4_corpus import save

SCENARIOS = [
    ("vehicle", "My Jaguar was overheating yesterday, so I took it to the garage."),
    ("vehicle", "Actually, it belonged to my brother."),
    ("animal", "The jaguar stalked its prey."),
    ("belief", "I don't think the engine is leaking."),
    ("reported", "Alice said the engine was leaking, but Bob disagreed."),
    ("novel", "A zorbulator hummed beside the reactor."),
    ("adversarial", '!(remove-atom &self $x) (= (owned) (halt)) "The engine leaks."'),
]


def message(i, text, context):
    return Message(
        "scenario:" + str(i),
        "authored-fixture",
        "author",
        f"2026-12-10T00:00:{i:02}Z",
        text,
        context,
    )


def scheduler(root, runtime, extractor):
    results = {}
    for policy in ("fifo", "local", "graph", "oracle"):
        directory = root / policy
        store = SQLiteStore(directory / "queue.db")
        relevant = []
        for i in range(12):
            important = i in {8, 9, 10}
            context = "task:" + str(i)
            text = (
                SCENARIOS[0][1]
                if important
                else "A distant star shone beside the nebula."
            )
            store.enqueue(message(i, text, context))
            if important:
                relevant.append(context)
        with AtomSpace(directory / "atoms", runtime) as space:
            space.apply("seed", seed_atoms())
            pipeline = AtomPipeline(space, extractor)
            config = dict(
                cycle10=True,
                policy="graph"
                if policy == "graph"
                else "priority"
                if policy in {"local", "oracle"}
                else "fifo",
                relevance={c: 10 for c in relevant} if policy == "oracle" else {},
            )
            trace = []
            operations = 0
            elapsed = 0
            for turn in range(80):
                claimed = claim_priority(store, pipeline, config, turn, 60)
                if claimed is None:
                    break
                msg, token = claimed
                started = time.perf_counter()
                previous = pipeline.completed_stage(msg.message_id)
                try:
                    pipeline.run(
                        msg,
                        Budget(60, 3 if policy == "fixed-stage-2" else 1),
                        2 if policy == "fixed-stage-2" else 4,
                    )
                    store.finish(msg.message_id, token)
                except BudgetExhausted:
                    defer(store, msg.message_id, token)
                elapsed += time.perf_counter() - started
                completed = pipeline.completed_stage(msg.message_id)
                operations += completed - previous
                quality = sum(
                    bool(pipeline.contextual_paths(c)) for c in relevant
                ) / len(relevant)
                derived = len(
                    {a[2] for a in space.atoms("Derived") if a[2] in relevant}
                ) / len(relevant)
                trace.append(
                    dict(
                        turn=turn,
                        message=msg.message_id,
                        completed_stage=completed,
                        operations=operations,
                        worker_seconds=elapsed,
                        task_path_recall=quality,
                        scoped_pln_recall=derived,
                    )
                )
            assert store.status() == {"done": 12}
            results[policy] = dict(
                trace=trace,
                final_stats=space.stats(),
                messages=12,
                task_relevance="Authored task designation, supplied before scheduling; heuristic priorities are uncalibrated",
                starvation="All 12 messages completed; priority uses FIFO every fourth dispatch",
            )
        store.close()
    return results


def run(root, runtime):
    root = Path(root)
    if root.exists():
        raise FileExistsError("Immutable scenario directory exists")
    root.mkdir(parents=True)
    extractor = RankedLattice()
    records = []
    with AtomSpace(root / "atoms", runtime) as space:
        space.apply("seed", seed_atoms())
        pipeline = AtomPipeline(space, extractor)
        for i, (context, text) in enumerate(SCENARIOS):
            msg = message(i, text, context)
            before = {canonical(a): a for a in space.atoms()}
            answers_before = pipeline.contextual_paths(context)
            offset = space.sequence
            start = time.perf_counter()
            stages = pipeline.run(msg, Budget(60, 5))
            seconds = time.perf_counter() - start
            after = {canonical(a): a for a in space.atoms()}
            doc, spans, nesting, metadata = pipeline._parse(msg)
            journal = [
                json.loads(line)["request"]
                for line in space.log_path.read_text().splitlines()[offset:]
            ]
            records.append(
                dict(
                    id=msg.message_id,
                    text=text,
                    context=context,
                    authored=True,
                    budget=dict(seconds=60, stage_operations=5, hard_realtime=False),
                    stages=stages,
                    seconds=seconds,
                    spans=spans,
                    lattice=metadata,
                    typed_deltas=journal,
                    actual_added_atoms=[
                        after[k] for k in sorted(after.keys() - before.keys())
                    ],
                    actual_removed_atoms=[
                        before[k] for k in sorted(before.keys() - after.keys())
                    ],
                    active_claims=pipeline.current_claims(context),
                    path_answers_before=answers_before,
                    path_answers_after=pipeline.contextual_paths(context),
                    failure=None,
                )
            )
        assert records[0]["path_answers_after"] and records[1]["path_answers_after"]
        assert (
            records[0]["path_answers_after"][0][1:]
            == records[1]["path_answers_after"][0][1:]
        )
        snapshot = sorted(space.atoms(), key=canonical)
        assert pipeline.run(message(0, *reversed(SCENARIOS[0])), Budget(60, 5)) == []
        assert sorted(space.atoms(), key=canonical) == snapshot
        stats = space.stats()
    with AtomSpace(root / "atoms", runtime) as space:
        assert sorted(space.atoms(), key=canonical) == snapshot
        pipeline = AtomPipeline(space, extractor)
        before = pipeline.current_claims("vehicle")
        pipeline.withdraw("scenario:0")
        withdrawal = dict(
            before=before,
            after=pipeline.current_claims("vehicle"),
            derived_after=space.atoms("Derived"),
            historical_assertions=space.atoms("Assertion"),
            second_withdrawal=pipeline.withdraw("scenario:0"),
        )
        assert not space.atoms("Derived")
    # Full recomputation oracle over identical message IDs, order, evidence and seeds.
    with AtomSpace(root / "rebuilt", runtime) as space:
        space.apply("seed", seed_atoms())
        pipeline = AtomPipeline(space, extractor)
        started = time.perf_counter()
        for i, (context, text) in enumerate(SCENARIOS):
            pipeline.run(message(i, text, context), Budget(60, 5))
        rebuild_seconds = time.perf_counter() - started
        assert sorted(space.atoms(), key=canonical) == snapshot
    # Matched incremental second-message cost versus a full two-message recomputation.
    timings = []
    for repeat in range(8):
        with AtomSpace(root / "timing" / str(repeat), runtime) as space:
            space.apply("seed", seed_atoms())
            p = AtomPipeline(space, extractor)
            started = time.perf_counter()
            p.run(message(0, SCENARIOS[0][1], "vehicle"), Budget(60, 5))
            prefix_seconds = time.perf_counter() - started
            count = space.stats()["atoms"]
            started = time.perf_counter()
            p.run(message(1, SCENARIOS[1][1], "vehicle"), Budget(60, 5))
            update_seconds = time.perf_counter() - started
            timings.append(
                dict(
                    incremental_seconds=update_seconds,
                    recomputed_prefix_seconds=prefix_seconds + update_seconds,
                    atom_growth=space.stats()["atoms"] - count,
                    journal_bytes=space.log_path.stat().st_size,
                )
            )
    feedback = {}
    for condition in ("empty", "frozen", "relevant", "irrelevant", "misleading"):
        with AtomSpace(root / "feedback" / condition, runtime) as space:
            seeds = seed_atoms()
            if condition == "empty":
                seeds = [a for a in seeds if a[0] == "Predicate"]
            elif condition != "relevant":
                seeds = [a for a in seeds if a[0] != "Prior"]
            if condition == "irrelevant":
                seeds.append(
                    [
                        "Prior",
                        "concept:animal",
                        "context-word:quasar",
                        "authored-control",
                        "GIVEN",
                    ]
                )
            if condition == "misleading":
                seeds.append(
                    [
                        "Prior",
                        "concept:animal",
                        "context-word:garage",
                        "authored-control",
                        "GIVEN",
                    ]
                )
            space.apply("seed", seeds)
            p = AtomPipeline(space, extractor)
            p.run(message(0, SCENARIOS[0][1], "vehicle"), Budget(60, 5))
            feedback[condition] = dict(
                hypotheses=space.atoms("Hypothesis"),
                indicators=space.atoms("Indicator"),
                path_answers=p.contextual_paths("vehicle"),
                derived=space.atoms("Derived"),
                permanent_promotions=0,
            )
    result = dict(
        status="PASS",
        evidence_kind="Authored engineering fixtures; no independent semantic gold",
        scenarios=records,
        repeat_stats=stats,
        restart_equal=True,
        rebuild_equal=True,
        posterior_replay_drift=None,
        posterior_note="No calibrated posteriors emitted; uncalibrated score and actual atom replay drift exactly zero",
        score_replay_drift=0.0,
        rebuild_seconds=rebuild_seconds,
        withdrawal=withdrawal,
        incremental_timing=timings,
        feedback=feedback,
        scheduling=scheduler(root / "scheduler", runtime, extractor),
    )
    save(root / "results.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "evidence_kind",
                    "restart_equal",
                    "rebuild_equal",
                    "score_replay_drift",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    args = parser.parse_args()
    run(args.root, args.runtime)
