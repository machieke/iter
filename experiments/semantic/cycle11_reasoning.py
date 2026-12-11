"""Same observed atoms and queries for lookup, rules and actual pinned PLN."""

import argparse
import time
from pathlib import Path

from perception.atom_pipeline import role, seed_atoms
from perception.atomspace import AtomSpace, canonical
from perception.composition import (
    CompositionalPipeline as ContextPipeline,
    RoleLattice as RankedLattice,
)
from perception.contracts import Message
from perception.scheduling import Budget
from .cycle4_corpus import save


def run(output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = RankedLattice()
    records = []
    texts = [
        "The engine overheated.",
        "The engine did not overheat.",
        "The engine might overheat.",
        "Alice said the engine overheated.",
        "Did the engine overheat?",
        "The engine overheated, but Bob said it did not overheat.",
    ]
    for i, text in enumerate(texts):
        m = Message(str(i), "fixture", "alice", "2026", text, "reasoning")
        with AtomSpace(output / str(i), runtime) as s:
            s.apply("seed", seed_atoms())
            p = ContextPipeline(s, extractor)
            p.run(m, Budget(30, 5), 3)
            claims = p.current_claims("reasoning")
            events = [a[1] for a in s.atoms("Event") if a[3] == "predicate:overheat"]
            answers = []
            for event in events:
                qualifying = [
                    c
                    for c in claims
                    if role(c["expression"], "event") == event
                    and c["assertion"][5:7] == ["POSITIVE", "ASSERTED"]
                    and c["assertion"][8:] == ["DIRECT", "UNQUOTED"]
                ]
                t = time.perf_counter()
                lookup = any(
                    a[3] == ["ScopedInspection", "reasoning", event]
                    for a in s.atoms("Derived")
                )
                lookup_seconds = time.perf_counter() - t
                t = time.perf_counter()
                rules = bool(qualifying)
                rule_seconds = time.perf_counter() - t
                t = time.perf_counter()
                pln = s.pln("reasoning", event)
                pln_seconds = time.perf_counter() - t
                assert (pln["confidence"] > 0) == rules
                again = s.pln("reasoning", event)
                assert (
                    pln["strength"] == again["strength"]
                    and pln["confidence"] == again["confidence"]
                )
                answers.append(
                    dict(
                        event=event,
                        lookup=lookup,
                        rules=rules,
                        pln=pln,
                        lookup_seconds=lookup_seconds,
                        rule_seconds=rule_seconds,
                        pln_seconds=pln_seconds,
                        truth_source="Authored mechanics constants; not fitted reliability",
                    )
                )
            p.run(m, Budget(30, 5), 4)
            snapshot = sorted(s.atoms(), key=canonical)
            p.withdraw(m.message_id)
            assert not s.atoms("Derived")
            withdrawn = sorted(s.atoms(), key=canonical)
        with AtomSpace(output / (str(i) + "-rebuild"), runtime) as s:
            s.apply("seed", seed_atoms())
            p = ContextPipeline(s, extractor)
            p.run(m, Budget(30, 5))
            assert snapshot == sorted(s.atoms(), key=canonical)
            p.withdraw(m.message_id)
            assert withdrawn == sorted(s.atoms(), key=canonical)
        records.append(
            dict(
                text=text,
                claims=claims,
                event_count=len(events),
                answers=answers,
                withdraw_rebuild_equal=True,
            )
        )
    save(
        output / "results.json",
        dict(
            status="PASS",
            authored=True,
            records=records,
            informative_queries=sum(
                bool(a["rules"]) for r in records for a in r["answers"]
            ),
            total_queries=sum(len(r["answers"]) for r in records),
            independent_utility_gate="BLOCKED_ANNOTATION",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.runtime)
