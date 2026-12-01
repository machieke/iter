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


def test_confident_encoder_does_not_skip_authoritative_withdrawal():
    import asyncio

    from perception.calibration import Calibrator
    from perception.context import ConservativeExtractor
    from perception.contracts import (
        Concept,
        ContextualEmbedding,
        Message,
        Prototype,
        SemanticSpace,
    )
    from perception.memory import ConceptMemory
    from perception.pipeline import PerceptionPipeline
    from perception.scheduling import Budget

    space = SemanticSpace("fixture", "1", "tokens", "mean", 2)

    class Encoder:
        def capabilities(self):
            return {"fixture": True}

        def encode_spans(self, context, spans):
            return [
                ContextualEmbedding(
                    s.span_id, s.span_id, space, [1, 0], context.context_id
                )
                for s in spans
            ]

    class Runner:
        async def call(self, component, method, args, budget):
            budget.reserve()
            return getattr(component, method)(*args)

    class Reasoner:
        calls = 0

        async def refine(self, hypotheses, relations, budget):
            assert any(h.status == "PROVISIONALLY_GROUNDED" for h in hypotheses)
            self.calls += 1
            return []

    async def scenario():
        extractor = ConservativeExtractor(["bank"])
        message = Message("first", "test", "user", "now", "bank", "conversation")
        concepts = ConceptMemory(
            [
                Concept(
                    c,
                    ["bank"],
                    semantic_prototypes=[Prototype(space.space_id, v, ["definition"])],
                )
                for c, v in [("a", [1, 0]), ("b", [0, 1])]
            ]
        )
        calibration = Calibrator(
            ["score", "unknown"],
            [20, -3],
            ["train"],
            ["cal"],
            "fixture",
            required_space_ids=[space.space_id],
            candidate_policy="alias-gated-v1",
        )
        reasoner = Reasoner()
        pipeline = PerceptionPipeline(
            extractor,
            concepts,
            [Encoder()],
            calibration,
            reasoner=reasoner,
            runner=Runner(),
            calibration_confidence=0.99,
            reasoner_snapshot_owner="owner",
        )
        span = next(
            s for s in extractor.extract(message)[0] if s.span_type == "CONCEPT"
        )
        pipeline.memory.activate(span.span_id, ["a", "b"])
        old = evidence("old", True)
        old.span_id = span.span_id
        reconcile_reasoner_snapshot(pipeline.memory, [old], [span.span_id], "owner")
        updates = [u async for u in pipeline.perceive(message, [], Budget(10, 3))]
        assert reasoner.calls == 1 and "reasoned" in [u.stage for u in updates]
        assert not pipeline.memory.evidence["old"].active

    asyncio.run(scenario())


@pytest.mark.parametrize("indexed", [False, True])
def test_packet_candidate_change_retires_incompatible_external_support(indexed):
    from perception.evidence import EvidenceLedger, EvidencePacket

    memory = WorkingMemory()
    memory.activate("s", ["a", "b"])
    ledger = (IndexedEvidenceLedger if indexed else EvidenceLedger)(memory, ["cal"])
    reconcile_reasoner_snapshot(
        memory, [evidence("external", True)], ["s"], "owner", ledger
    )
    packet = EvidencePacket(
        "s",
        ["new"],
        "source",
        "now",
        {"a": 1.0, "c": 2.0, UNKNOWN: 1.0},
        "cal",
        "new-source",
    )
    ledger.apply(packet, ["a", "c"])
    assert not memory.evidence["external"].active
    oracle = WorkingMemory()
    rebuilt = EvidenceLedger(oracle, ["cal"])
    rebuilt.apply(packet, ["a", "c"])
    assert [
        (h.candidate_concept_id, h.probability) for h in memory.hypotheses["s"]
    ] == [(h.candidate_concept_id, h.probability) for h in oracle.hypotheses["s"]]
