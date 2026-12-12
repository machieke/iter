"""Randomized repeated warm/parser-cold authored native scheduling controls."""

import argparse
import random
import time
from pathlib import Path
from perception.atomspace import identity
from .cycle11_scenarios import AtomSpace
from perception.joint_grounding import JointPipeline
from perception.registration_lattice import RegistrationLattice
from perception.composition import native_frames
from perception.scheduling import Budget, BudgetExhausted
from .cycle11_scenarios import message
from .cycle4_corpus import save


def run(output, runtime):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    text = "A distant star shone beside the nebula. Alice inspected a car. The mechanic repaired the engine. The engine overheated."
    m = message(0, text, "schedule13")
    records = []
    policies = ["fifo", "local", "graph", "task", "random", "oracle"]
    for warm in [False, True]:
        for seed in range(3):
            order = policies.copy()
            random.Random(seed + 13).shuffle(order)
            for position, policy in enumerate(order):
                ex = RegistrationLattice("high-recall", 512)
                if warm:
                    ex.parse(m)
                start = time.perf_counter()
                with AtomSpace(out / f"{warm}-{seed}-{policy}", runtime) as space:
                    p = JointPipeline(
                        space,
                        ex,
                        selector="none",
                        policy=policy,
                        identity_policy="lexical",
                        antecedent_limit=16,
                    )
                    p.register(m, Budget(120, 0))
                    targets = [
                        r["id"]
                        for r in p.rows(m.message_id)
                        if "PREDICATE_TRIGGER" in r["kinds"]
                        and r["surface"] in {"repaired", "overheated"}
                    ]
                    space.apply(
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
                    for i in range(1200):
                        if not p.work(m.message_id):
                            break
                        try:
                            p.run(m, Budget(120, 1))
                        except BudgetExhausted:
                            pass
                        frames = native_frames(space, m.conversation_id)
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
                                seconds=time.perf_counter() - start,
                                native_queries=space.query_calls,
                                utility=utility,
                                pending=len(p.work(m.message_id)),
                            )
                        )
                    assert not p.work(m.message_id)
                    auc = 0
                    last = 0
                    u = 0
                    for t in trace:
                        auc += u * (t["seconds"] - last)
                        last = t["seconds"]
                        u = t["utility"]
                    records.append(
                        dict(
                            warm=warm,
                            seed=seed,
                            order=position,
                            policy=policy,
                            trace=trace,
                            seconds=last,
                            first_useful_seconds=next(
                                (t["seconds"] for t in trace if t["utility"]), None
                            ),
                            auc=auc / max(last, 1e-12),
                            registered=len(p.rows(m.message_id)),
                            queries=space.query_calls,
                            starvation=False,
                            encoder_forwards=0,
                        )
                    )
                save(out / "progress.json", records)
                print(f"{warm=} {seed=} {policy=} {last=:.3f}", flush=True)
    matches = []
    for warm in [False, True]:
        for seed in range(3):
            fifo = next(
                r
                for r in records
                if r["warm"] == warm and r["seed"] == seed and r["policy"] == "fifo"
            )
            task = next(
                r
                for r in records
                if r["warm"] == warm and r["seed"] == seed and r["policy"] == "task"
            )
            for a in fifo["trace"]:
                b = min(task["trace"], key=lambda t: abs(t["seconds"] - a["seconds"]))
                if abs(a["seconds"] - b["seconds"]) / max(0.001, a["seconds"]) <= 0.05:
                    matches.append(
                        dict(
                            warm=warm,
                            seed=seed,
                            fifo=a,
                            task=b,
                            gain=b["utility"] - a["utility"],
                        )
                    )
    save(
        out / "results.json",
        dict(
            records=records,
            matches=matches,
            parity_tolerance=0.05,
            status="AUTHORED_MECHANICS_ONLY",
            independent_gate="BLOCKED_ANNOTATION",
            scope="Elapsed includes native startup, registration, routing, readback and persistence. Cold means a new parser instance; OS cache and imported modules are uncontrolled. Warm parser preparation excluded, all other costs included. No model/API quality inference.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.runtime)
