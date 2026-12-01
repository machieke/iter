import copy
import json
import random

import pytest

from perception.contracts import UNKNOWN, Evidence, RelationHypothesis
from perception.evidence import EvidenceLedger, EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory


def stable(value):
    if isinstance(value, dict):
        return {
            k: stable(v)
            for k, v in value.items()
            if k not in {"timestamp", "last_updated"}
        }
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def packet(index, span="s", candidates=("a", "b"), **kwargs):
    likelihoods = {k: 1.0 + (index % 7) / 3 for k in candidates}
    likelihoods[UNKNOWN] = 1.0
    return EvidencePacket(
        span,
        [f"o:{index}"],
        "source",
        str(index),
        likelihoods,
        "cal",
        f"group:{index % 11}",
        **kwargs,
    )


def compare(reference, indexed):
    assert stable(reference.memory.snapshot()) == stable(indexed.memory.snapshot())
    assert reference.snapshot() == indexed.snapshot()


def test_indexed_randomized_reference_oracle_and_restart():
    rng = random.Random(5)
    reference = EvidenceLedger(WorkingMemory(), ["cal"])
    indexed = IndexedEvidenceLedger(WorkingMemory(), ["cal"])
    for i in range(500):
        span = f"s:{rng.randrange(12)}"
        candidates = ["a", "b"] if rng.random() < 0.8 else ["a", "b", "c"]
        if i % 19 == 0:
            reference.activate(span, candidates)
            indexed.activate(span, candidates)
        else:
            active = sorted(reference.packets.keys() - reference.retired)
            deps = rng.sample(active, min(len(active), 2)) if rng.random() < 0.3 else []
            retracts = (
                rng.sample(active, min(len(active), 1)) if rng.random() < 0.2 else []
            )
            p = packet(
                i,
                span,
                candidates,
                dependencies=deps,
                retracts=retracts,
                kind="snapshot" if rng.random() < 0.4 else "clue",
            )
            before = stable(indexed.memory.snapshot())
            try:
                expected = reference.apply(p, candidates)
            except ValueError:
                with pytest.raises(ValueError):
                    indexed.apply(p, candidates)
                assert stable(indexed.memory.snapshot()) == before
            else:
                assert indexed.apply(p, candidates) == expected
                if i % 7 == 0:
                    assert indexed.apply(p, candidates) == reference.apply(
                        p, candidates
                    )
        if i % 23 == 0:
            relation = RelationHypothesis(
                f"r:{i}", "m", span, "related", "o", {}, [], [span]
            )
            child = RelationHypothesis(
                f"child:{i}", "m", span, "derived", "o", {}, [], [relation.relation_id]
            )
            for ledger in (reference, indexed):
                ledger.memory.add_relation(copy.deepcopy(relation))
                ledger.memory.add_relation(copy.deepcopy(child))
        compare(reference, indexed)
        if i % 61 == 0:
            reference = EvidenceLedger.restore(
                WorkingMemory.restore(
                    json.loads(json.dumps(reference.memory.snapshot()))
                ),
                reference.snapshot(),
            )
            indexed = IndexedEvidenceLedger.restore(
                WorkingMemory.restore(
                    json.loads(json.dumps(indexed.memory.snapshot()))
                ),
                indexed.snapshot(),
            )
            compare(reference, indexed)


def test_external_reasoner_evidence_and_relation_updates_are_indexed():
    ledgers = [
        kind(WorkingMemory(), ["cal"])
        for kind in (EvidenceLedger, IndexedEvidenceLedger)
    ]
    p = packet(1)
    for ledger in ledgers:
        ledger.apply(p, ["a", "b"])
        ledger.memory.add_evidence(
            Evidence(
                "external",
                "s",
                "relational",
                {"a": 2.0, "b": 0.5, UNKNOWN: 1.0},
                0.4,
                "r",
                "cal",
                ["r-observation"],
            )
        )
        ledger.memory.add_relation(
            RelationHypothesis("rel", "m", "s", "p", "o", {}, [], ["s"])
        )
        ledger.memory.add_relation(
            RelationHypothesis("rel", "m", "s", "p", "o", {}, [], ["unrelated"])
        )
        ledger.apply(packet(2, retracts=[p.packet_id]), ["a", "b"])
    compare(*ledgers)
    assert ledgers[1].memory.relations["rel"].status == "ACTIVE"


def test_failed_transaction_does_not_publish_partial_retraction():
    ledger = IndexedEvidenceLedger(WorkingMemory(), ["cal"])
    first = packet(1)
    ledger.apply(first, ["a", "b"])
    state = copy.deepcopy(ledger.memory.snapshot())
    bad = packet(2, dependencies=[first.packet_id], retracts=[first.packet_id])
    with pytest.raises(ValueError):
        ledger.apply(bad, ["a", "b"])
    assert ledger.memory.snapshot() == state
    assert not ledger.retired
