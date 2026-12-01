import asyncio
import json
import time
from dataclasses import replace

import numpy as np
import pytest

from perception.alignment import (
    TransformationRegistry,
    evaluate_transitivity,
    fit_alignment,
    fit_pca,
)
from perception.calibration import fit_calibrator
from perception.context import ConservativeExtractor, assemble_context, span
from perception.contracts import (
    UNKNOWN,
    Concept,
    ContextualEmbedding,
    Evidence,
    Message,
    RelationHypothesis,
    SemanticSpace,
)
from perception.encoders import EncodedContext, MarkedTargetEncoder, pool_span
from perception.evaluation import classification_metrics, validate_splits
from perception.memory import ConceptMemory, UnknownBuffer, WorkingMemory
from perception.pipeline import PerceptionPipeline
from perception.pln import TruthConversion, TruthValue, export_hypotheses
from perception.scheduling import Budget, BudgetExhausted, ProcessRunner
from perception.storage import SQLiteStore


def message(
    text="The Jaguar might not need maintenance.", identifier="m1", conversation="c1"
):
    return Message(
        identifier, "terminal", "test-user", "2026-12-01T10:00:00Z", text, conversation
    )


def test_context_offsets_unicode_and_conversation_isolation():
    first = message("Café 🐆", "m0")
    current = message("Its engine is overheating.")
    context = assemble_context(current, [message("secret", "x", "other"), first])
    start, end = context.locate("m1", 4, 10)
    assert context.text[start:end] == "engine"
    assert "secret" not in context.text
    assert context.locate("m0", 0, 4) == (0, 4)
    with pytest.raises(ValueError):
        assemble_context(current, [], max_chars=4)


def test_span_extraction_preserves_overlap_qualifiers_and_surface():
    current = message(
        "The mechanic thinks the Jaguar might not have an engine problem."
    )
    spans, relations = ConservativeExtractor(["Jaguar", "engine problem"]).extract(
        current
    )
    assert {s.span_type for s in spans} >= {"CONCEPT", "MODALITY", "NEGATION", "EVENT"}
    assert any(s.surface_form == "engine problem" and s.parent_span_ids for s in spans)
    assert all(
        current.content[s.start_offset : s.end_offset] == s.surface_form for s in spans
    )
    assert (
        relations == []
    )  # Offline token heuristics cannot assert a causal or medical relation.


def test_pooling_uses_one_encoded_context_and_excludes_special_tokens():
    current = message("red fox")
    context = assemble_context(current, [])
    space = SemanticSpace("test", "fixture-v1", "last", "mean", 2, "none")
    encoded = EncodedContext(
        context,
        [(0, 0), (0, 3), (4, 7), (0, 0)],
        np.array([[999, 999], [2, 0], [0, 4], [999, 999]]),
        space,
    )
    first = pool_span(encoded, span(current, 0, 3))
    both = pool_span(encoded, span(current, 0, 7))
    assert first.vector == [2, 0]
    assert both.vector == [1, 2]
    assert first.context_reference == both.context_reference
    truncated = replace(
        encoded, offsets=[(0, 0), (0, 3)], token_vectors=np.array([[0, 0], [2, 0]])
    )
    with pytest.raises(ValueError, match="complete span"):
        pool_span(truncated, span(current, 0, 7))


def test_space_identity_accounts_for_every_configuration():
    base = SemanticSpace("model", "revision", "last", "mean", 2)
    assert (
        len(
            {
                base.space_id,
                replace(base, layer_id="3").space_id,
                replace(base, pooling_strategy="first-token").space_id,
                replace(base, model_revision="revision2").space_id,
                replace(base, preprocessing="different").space_id,
            }
        )
        == 5
    )


def test_marked_target_endpoint_is_explicitly_not_late_chunking():
    seen = []

    def transport(payload):
        seen.append(payload)
        return {"data": [{"index": 0, "embedding": [3, 4]}]}

    encoder = MarkedTargetEncoder(
        "unused", "opaque", "revision", 2, transport=transport
    )
    current = message("red fox")
    result = encoder.encode_spans(assemble_context(current, []), [span(current, 4, 7)])
    assert seen[0]["input"] == ["red <target>fox</target>"]
    assert not encoder.capabilities()["late_chunking"]
    assert np.allclose(result[0].vector, [0.6, 0.8])


@pytest.mark.parametrize(
    "centered,scaling", [(False, False), (True, False), (True, True)]
)
def test_alignment_recovers_known_map_on_held_out_vectors(centered, scaling):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5))
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    offset = np.arange(5) if centered else 0
    scale = 2.4 if scaling else 1
    y = scale * x @ q + offset
    fitted = fit_alignment(x[:50], y[:50], "a", "b", centered=centered, scaling=scaling)
    assert np.allclose(fitted.apply(x[50:], "a"), y[50:], atol=1e-10)
    with pytest.raises(ValueError, match="mismatch"):
        fitted.apply(x, "different-revision")


def test_rotation_reflection_and_projection_are_distinct():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(100, 4))
    y = x * np.array([-1, 1, 1, 1])
    reflection = fit_alignment(x, y, "a", "b")
    proper = fit_alignment(x, y, "a", "b", proper_rotation=True)
    assert np.linalg.det(reflection.transformation_matrix) < 0
    assert np.linalg.det(proper.transformation_matrix) > 0
    rectangular = fit_alignment(x, y[:, :2], "a", "c")
    assert rectangular.method == "rectangular-semi-orthogonal"
    assert rectangular.validation_metrics["projection_loss"] > 0
    pca = fit_pca(x, "a", 2)
    assert pca.method == "pca-projection"
    assert 0 < pca.validation_metrics["explained_variance_ratio"] < 1


def test_composition_includes_centers_and_scales_and_reports_direct_maps():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 3))
    y = x @ np.diag([-1, 1, 1]) * 2 + 3
    z = y[:, [1, 2, 0]] * 3 - 7
    ab = fit_alignment(x[:40], y[:40], "a", "b", centered=True, scaling=True)
    bc = fit_alignment(y[:40], z[:40], "b", "c", centered=True, scaling=True)
    ac = fit_alignment(x[:40], z[:40], "a", "c", centered=True, scaling=True)
    ca = fit_alignment(z[:40], x[:40], "c", "a", centered=True, scaling=True)
    assert np.allclose(ab.then(bc).apply(x[40:], "a"), z[40:])
    metrics = evaluate_transitivity(ab, bc, ac, ca, x[40:], y[40:], z[40:])
    assert metrics["independently_fit"] and metrics["cycle_rmse"] < 1e-10
    assert metrics["direct"]["recall_at_1"] == 1


def test_registry_roundtrip_integrity_and_idempotence(tmp_path):
    transform = fit_alignment(
        [[1, 0], [0, 1], [1, 1]], [[0, 1], [1, 0], [1, 1]], "a", "b"
    )
    registry = TransformationRegistry(tmp_path)
    identifier = registry.register(transform)
    assert registry.register(transform) == identifier
    assert registry.get(identifier).transformation_id == identifier
    path = next(tmp_path.glob("*.json"))
    data = json.loads(path.read_text())
    data["scale"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        registry.get(identifier)


def evidence(
    identifier="e1", likelihoods=None, group="g1", observations=None, confidence=0.9
):
    return Evidence(
        identifier,
        "span1",
        "fixture",
        likelihoods or {"animal": 0.1, "vehicle": 10, UNKNOWN: 0.1},
        confidence,
        group,
        "test-calibration",
        observations or ["m1"],
        {"fixture": True},
    )


def test_prior_and_retrieval_do_not_masquerade_as_calibration():
    memory = WorkingMemory()
    hypotheses = memory.activate("span1", ["animal", "vehicle"])
    assert sum(h.probability for h in hypotheses) == 1
    assert {h.evidence_confidence for h in hypotheses} == {0}
    assert not any(h.status == "PROVISIONALLY_GROUNDED" for h in hypotheses)
    assert next(
        h for h in hypotheses if h.candidate_concept_id == UNKNOWN
    ).probability == pytest.approx(0.2)


def test_dependent_model_agreement_does_not_double_count():
    memory = WorkingMemory()
    memory.activate("span1", ["animal", "vehicle"])
    first = memory.add_evidence(evidence())
    repeated = memory.add_evidence(evidence())
    correlated = memory.add_evidence(
        evidence("e2", group="different-model", observations=["m1", "m2"])
    )
    assert [h.probability for h in first] == [h.probability for h in repeated]
    assert [h.probability for h in correlated] == pytest.approx(
        [h.probability for h in first]
    )
    assert correlated[0].evidence_confidence == pytest.approx(0.9)
    with pytest.raises(ValueError, match="immutable"):
        memory.add_evidence(evidence(confidence=0.4))


def test_retraction_revises_and_transitively_invalidates_conclusions():
    memory = WorkingMemory()
    memory.activate("span1", ["animal", "vehicle"])
    memory.add_evidence(evidence())
    memory.add_relation(
        RelationHypothesis(
            "r1", "m1", "span1", "has-part", "engine", {}, ["e1"], ["span1"]
        )
    )
    memory.add_relation(
        RelationHypothesis(
            "r2", "m1", "span1", "requires", "maintenance", {}, ["e1"], ["r1"]
        )
    )
    restored = memory.retract("e1", "source corrected its claim")
    assert next(
        h.probability for h in restored if h.candidate_concept_id == "vehicle"
    ) == pytest.approx(0.4)
    assert all(r.status == "SUPERSEDED" for r in memory.relations.values())
    assert WorkingMemory.restore(memory.snapshot()).snapshot() == memory.snapshot()


def test_concept_alias_collision_and_unknown():
    concepts = ConceptMemory(
        [Concept("animal", ["Jaguar"]), Concept("vehicle", ["Jaguar"])]
    )
    assert set(concepts.retrieve("jaguar")) == {"animal", "vehicle", UNKNOWN}
    assert set(concepts.retrieve("unrecognized")) == {UNKNOWN}


def test_unknown_discovery_requires_observations_and_distinct_sources():
    space = SemanticSpace("fixture", "1", "last", "mean", 2)
    buffer = UnknownBuffer()
    for i in range(3):
        embedding = ContextualEmbedding(str(i), str(i), space, [1, 0], "ctx")
        buffer.observe(str(i), embedding, "one-source", "new thing")
    assert buffer.propose() == []
    buffer.observe(
        "3",
        ContextualEmbedding("3", "3", space, [1, 0], "ctx"),
        "another-source",
        "new thing",
    )
    assert buffer.propose()[0]["status"] == "PROPOSED"


def test_calibration_rejects_leakage_and_metrics_are_finite():
    example = {
        "id": "c1",
        "label": "vehicle",
        "candidates": {"vehicle": {"similarity": 0.9}, UNKNOWN: {"unknown": 1}},
    }
    with pytest.raises(ValueError, match="separate"):
        fit_calibrator([example], ["similarity"], training_ids=["c1"])
    artifact = fit_calibrator([example], ["similarity", "unknown"], training_ids=["t1"])
    assert artifact.likelihoods(example["candidates"])["vehicle"] > 1
    metrics = classification_metrics(
        [{"a": 0.8, UNKNOWN: 0.2}, {"a": 0.1, UNKNOWN: 0.9}], ["a", UNKNOWN]
    )
    assert metrics["accuracy"] == 1 and metrics["unknown_recall"] == 1


def test_split_validation_catches_template_and_concept_leakage():
    row = {
        "id": "a",
        "split": "train",
        "text": "one",
        "expression": "x",
        "template_id": "t1",
        "concept_id": "c1",
        "domain": "d1",
    }
    other = dict(
        row, id="b", split="evaluation", text="two", expression="y", domain="d2"
    )
    with pytest.raises(ValueError, match="leakage"):
        validate_splits([row, other])


class SlowComponent:
    def run(self):
        time.sleep(10)


def test_noncooperative_component_is_killed_at_deadline():
    async def scenario():
        runner = ProcessRunner()
        start = time.monotonic()
        with pytest.raises(BudgetExhausted):
            await runner.call(SlowComponent(), "run", (), Budget(0.2, 1))
        assert time.monotonic() - start < 2
        assert not runner.workers

    asyncio.run(scenario())


def test_cancellation_prevents_component_execution():
    async def scenario():
        runner, budget = ProcessRunner(), Budget(5, 1)
        budget.cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            await runner.call(SlowComponent(), "run", (), budget)
        assert not runner.workers

    asyncio.run(scenario())


def test_sqlite_ingestion_is_idempotent_and_leases_are_owned(tmp_path):
    store = SQLiteStore(tmp_path / "state.db")
    current = message()
    assert store.enqueue(current)
    assert not store.enqueue(current)
    with pytest.raises(ValueError):
        store.enqueue(replace(current, content="different"))
    claimed, token = store.claim()
    assert claimed == current and store.claim() is None
    with pytest.raises(ValueError, match="lease"):
        store.finish(current.message_id, "wrong")
    store.finish(current.message_id, token)
    assert store.status() == {"done": 1}
    store.close()


def test_pipeline_emits_provisional_result_without_models_and_preserves_original(
    tmp_path,
):
    async def scenario():
        concepts = ConceptMemory(
            [Concept("animal", ["Jaguar"]), Concept("vehicle", ["Jaguar"])]
        )
        pipeline = PerceptionPipeline(ConservativeExtractor(["Jaguar"]), concepts)
        current = message()
        store = SQLiteStore(tmp_path / "state.db")
        store.enqueue(current)
        updates = []
        try:
            async for update in pipeline.perceive(current, [], Budget(10, 1)):
                updates.append(update)
                store.save_update(current, update, pipeline.snapshot())
            assert [u.stage for u in updates] == ["provisional", "complete"]
            assert {h["candidate_concept_id"] for h in updates[0].hypotheses} >= {
                "animal",
                "vehicle",
                UNKNOWN,
            }
            assert store.latest("c1")[0]["stage"] == "complete"
            assert store.load_state("c1")["memory"]["hypotheses"]
        finally:
            pipeline.close()
            store.close()

    asyncio.run(scenario())


def test_disabled_hooks_do_no_io_and_do_not_mutate_context(monkeypatch, tmp_path):
    monkeypatch.delenv("ITER_SEMANTIC_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    from perception.integration import append_context, capture

    messages = [{"role": "system", "content": "original"}]
    assert capture("test", "hello") is None
    assert append_context(messages, []) == (messages, [])
    assert list(tmp_path.iterdir()) == []


def test_enabled_ingress_preserves_source_metadata(monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema_version": 1, "database": "state.db"}))
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(config))
    from perception.integration import capture

    identifier = capture(
        "terminal",
        "original\nmessage",
        source_id="alice",
        message_id="source-id",
        conversation_id="session",
    )
    assert identifier == "source-id"
    store = SQLiteStore(tmp_path / "state.db")
    current, _ = store.claim()
    assert current.content == "original\nmessage" and current.source_id == "alice"
    assert current.provenance["source_identity_known"]
    store.close()


def test_pln_conversion_requires_an_explicit_matching_contract():
    conversion = TruthConversion(
        "calibration", "interpretation", 2, -1, "training-hash"
    )
    truth = TruthValue(0.8, 0.3)
    assert conversion.likelihood_ratio(truth, "interpretation") > 1
    with pytest.raises(ValueError, match="contract"):
        conversion.likelihood_ratio(truth, "causality")
    with pytest.raises(ValueError):
        TruthValue(1.1, 0.5)
    memory = WorkingMemory()
    hypotheses = memory.activate("span1", ["animal", "vehicle"])
    payload = export_hypotheses(hypotheses, [])
    assert "probability" in payload["interpretations"][0]
    assert "strength" not in payload["interpretations"][0]
