import copy

import pytest

from perception.contracts import UNKNOWN, Evidence, RelationHypothesis
from perception.derived import reconcile_reasoner_snapshot
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory


def evidence(identifier, positive):
    return Evidence(
        identifier,
        "s",
        "relational",
        {"a": 4.0 if positive else 0.25, "b": 0.25 if positive else 4.0, UNKNOWN: 1.0},
        0.8,
        "source",
        "cal",
        [identifier],
        {"epistemic_status": "authored-assumption"},
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_authoritative_reasoner_withdrawal_reinference_and_replay(indexed):
    memory = WorkingMemory()
    memory.activate("s", ["a", "b"])
    ledger = IndexedEvidenceLedger(memory, ["cal"]) if indexed else None
    first = evidence("first", True)
    reconcile_reasoner_snapshot(memory, [first], ["s"], "bridge", ledger)
    memory.add_relation(RelationHypothesis("r", "m", "s", "p", "o", {}, [], ["s"]))
    memory.add_relation(RelationHypothesis("child", "m", "s", "p", "o", {}, [], ["r"]))
    state = copy.deepcopy(memory.snapshot())
    assert reconcile_reasoner_snapshot(memory, [first], ["s"], "bridge", ledger)[
        "replay"
    ]
    assert memory.snapshot() == state
    result = reconcile_reasoner_snapshot(memory, [], ["s"], "bridge", ledger)
    assert result["retired"] == ["first"] and not memory.evidence["first"].active
    assert all(r.status == "SUPERSEDED" for r in memory.relations.values())
    assert [h.probability for h in memory.hypotheses["s"]] == [0.4, 0.4, 0.2]
    with pytest.raises(ValueError):
        reconcile_reasoner_snapshot(memory, [first], ["s"], "bridge", ledger)
    reconcile_reasoner_snapshot(
        memory, [evidence("second", False)], ["s"], "bridge", ledger
    )
    assert (
        max(memory.hypotheses["s"], key=lambda h: h.probability).candidate_concept_id
        == "b"
    )
    rebuilt = WorkingMemory()
    rebuilt.activate("s", ["a", "b"])
    reconcile_reasoner_snapshot(rebuilt, [evidence("second", False)], ["s"], "bridge")
    assert [h.probability for h in memory.hypotheses["s"]] == [
        h.probability for h in rebuilt.hypotheses["s"]
    ]


def test_invalid_snapshot_is_atomic_and_does_not_retire_another_owner():
    memory = WorkingMemory()
    memory.activate("s", ["a", "b"])
    ledger = IndexedEvidenceLedger(memory, ["cal"])
    reconcile_reasoner_snapshot(
        memory, [evidence("first", True)], ["s"], "owner-a", ledger
    )
    reconcile_reasoner_snapshot(memory, [], ["s"], "owner-b", ledger)
    assert memory.evidence["first"].active
    state = copy.deepcopy(memory.snapshot())
    bad = evidence("bad", False)
    bad.span_id = "unrelated"
    with pytest.raises(ValueError):
        reconcile_reasoner_snapshot(memory, [bad], ["s"], "owner-a", ledger)
    assert memory.snapshot() == state


def test_authoritative_owner_is_a_persistent_contract():
    from perception.memory import ConceptMemory
    from perception.pipeline import PerceptionPipeline

    with pytest.raises(ValueError):
        PerceptionPipeline(None, ConceptMemory(), reasoner_snapshot_owner="owner")
    pipeline = PerceptionPipeline(
        None, ConceptMemory(), reasoner=object(), reasoner_snapshot_owner="owner"
    )
    snapshot = pipeline.snapshot()
    pipeline.restore(snapshot)
    other = PerceptionPipeline(
        None, ConceptMemory(), reasoner=object(), reasoner_snapshot_owner="other"
    )
    with pytest.raises(ValueError):
        other.restore(snapshot)
    assert other.memory.version == 0
