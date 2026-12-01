import asyncio

import numpy as np

from perception.alignment import fit_alignment, fit_cca
from perception.calibration import Calibrator
from perception.context import ConservativeExtractor
from perception.contracts import (
    UNKNOWN,
    Concept,
    ContextualEmbedding,
    Message,
    Prototype,
    SemanticSpace,
)
from perception.memory import ConceptMemory
from perception.pipeline import PerceptionPipeline
from perception.scheduling import Budget

SPACE = SemanticSpace("test-fixture", "v1", "tokens", "mean", 2)


class FixtureEncoder:
    """Deliberately deterministic test fixture; never included in scientific benchmarks."""

    def capabilities(self):
        return {"fixture": True}

    def encode_spans(self, context, spans):
        vector = [0.0, 1.0] if "engine" in context.text else [1.0, 0.0]
        return [
            ContextualEmbedding(
                context.context_id + s.span_id,
                s.span_id,
                SPACE,
                vector,
                context.context_id,
            )
            for s in spans
        ]


def test_context_revision_changes_an_earlier_mention_without_a_domain_rule_in_memory():
    async def scenario():
        concepts = ConceptMemory(
            [
                Concept(
                    "animal",
                    ["Jaguar"],
                    semantic_prototypes=[
                        Prototype(SPACE.space_id, [1, 0], ["definition-a"])
                    ],
                ),
                Concept(
                    "vehicle",
                    ["Jaguar"],
                    semantic_prototypes=[
                        Prototype(SPACE.space_id, [0, 1], ["definition-v"])
                    ],
                ),
            ]
        )
        calibration = Calibrator(
            ["score", "unknown"],
            [8, -3],
            ["train"],
            ["cal"],
            "test-fixture",
            required_space_ids=[SPACE.space_id],
            candidate_policy="alias-gated-v1",
        )
        pipeline = PerceptionPipeline(
            ConservativeExtractor(["Jaguar"]),
            concepts,
            [FixtureEncoder()],
            calibration,
            calibration_confidence=0.9,
        )
        first = Message("first", "test", "user", "now", "Jaguar", "conversation")
        second = Message(
            "second", "test", "user", "later", "Its engine is hot.", "conversation"
        )
        try:
            async for _ in pipeline.perceive(first, [], Budget(10, 2)):
                pass
            target = next(
                s.span_id
                for s in pipeline.spans.values()
                if s.surface_form == "Jaguar" and s.span_type == "CONCEPT"
            )
            assert (
                max(
                    pipeline.memory.hypotheses[target], key=lambda h: h.probability
                ).candidate_concept_id
                == "animal"
            )
            snapshot = pipeline.snapshot()
            pipeline.restore(snapshot)
            async for _ in pipeline.perceive(second, [first], Budget(10, 2)):
                pass
            assert (
                max(
                    pipeline.memory.hypotheses[target], key=lambda h: h.probability
                ).candidate_concept_id
                == "vehicle"
            )
            active = [
                e
                for e in pipeline.memory.evidence.values()
                if e.span_id == target and e.active
            ]
            assert len(active) == 1 and active[0].observation_ids == ["first", "second"]
            assert any(
                event["event"] == "evidence_retracted"
                for event in pipeline.memory.history
            )
        finally:
            pipeline.close()

    asyncio.run(scenario())


def test_calibration_rejects_changed_encoder_revision_and_out_of_scope_candidates():
    calibration = Calibrator(
        ["score"],
        [2],
        [],
        ["cal"],
        "fixture",
        required_space_ids=[SPACE.space_id],
        candidate_policy="alias-gated-v1",
    )
    candidates = {"a": {"lexical": 1, "score": 0.8}, UNKNOWN: {"unknown": 1}}
    assert calibration.supports(candidates, [SPACE.space_id])
    assert not calibration.supports(candidates, ["another-revision"])
    assert not calibration.supports(
        {"a": {"score": 0.8}, UNKNOWN: {}}, [SPACE.space_id]
    )


def test_cca_and_ridge_are_evaluated_on_held_out_pairs():
    rng = np.random.default_rng(12)
    shared = rng.normal(size=(80, 2))
    x = shared @ rng.normal(size=(2, 4))
    y = shared @ rng.normal(size=(2, 3))
    a, b = fit_cca(x[:50], y[:50], "a", "b", 2)
    assert a.method == b.method == "cca-projection"
    ax, by = a.apply(x[50:], "a"), b.apply(y[50:], "b")
    assert np.corrcoef(ax[:, 0], by[:, 0])[0, 1] > 0.99
    ridge = fit_alignment(x[:50], y[:50], "a", "b", ridge=0.001)
    assert np.mean((ridge.apply(x[50:], "a") - y[50:]) ** 2) < 0.001


def test_pipeline_alignment_uses_registered_target_metadata_and_retains_native_vector():
    async def scenario():
        target = SemanticSpace("reference-fixture", "v1", "tokens", "mean", 2)
        transform = fit_alignment(
            [[1, 0], [0, 1], [1, 1]],
            [[0, 1], [1, 0], [1, 1]],
            SPACE.space_id,
            target.space_id,
        )
        concepts = ConceptMemory(
            [
                Concept(
                    "animal",
                    ["Jaguar"],
                    semantic_prototypes=[Prototype(target.space_id, [1, 0], ["a"])],
                ),
                Concept(
                    "vehicle",
                    ["Jaguar"],
                    semantic_prototypes=[Prototype(target.space_id, [0, 1], ["v"])],
                ),
            ]
        )
        calibration = Calibrator(
            ["score", "unknown"],
            [8, -3],
            ["t"],
            ["c"],
            "fixture",
            required_space_ids=[SPACE.space_id, target.space_id],
            candidate_policy="alias-gated-v1",
        )
        pipeline = PerceptionPipeline(
            ConservativeExtractor(["Jaguar"]),
            concepts,
            [FixtureEncoder()],
            calibration,
            [transform],
            calibration_confidence=0.9,
            semantic_spaces=[target],
        )
        current = Message("first", "test", "user", "now", "Jaguar", "conversation")
        try:
            async for _ in pipeline.perceive(current, [], Budget(10, 2)):
                pass
            native = list(pipeline.embeddings.values())[0]
            assert native.space == SPACE and native.vector == [1, 0]
            hypotheses = next(iter(pipeline.memory.hypotheses.values()))
            assert (
                max(hypotheses, key=lambda h: h.probability).candidate_concept_id
                == "vehicle"
            )
            evidence = next(iter(pipeline.memory.evidence.values()))
            assert evidence.provenance["transformation_ids"] == [
                transform.transformation_id
            ]
        finally:
            pipeline.close()

    asyncio.run(scenario())
