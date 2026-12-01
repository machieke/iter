import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.semantic.cycle4_corpus import load
from experiments.semantic.cycle4_metrics import (
    balanced_weights,
    fit_calibration,
    open_features,
    probabilities,
    rank_rows,
    ranked_summary,
    summary,
)
from perception.alignment import Transformation
from perception.contracts import UNKNOWN
from perception.representations import (
    RepresentationContract,
    apply_difference,
    context_difference,
)


def test_wsd_source_namespaces_preserve_labels_for_reused_archive_ids(tmp_path):
    from experiments.semantic.cycle4_corpus import save, wsd_identifier

    rows = [
        dict(
            id=wsd_identifier(source, "d000.s000.t000"),
            context_id=wsd_identifier(source, "d000.s000"),
            document=source + ":d000",
            source=source,
            text=text,
            split="evaluation",
        )
        for source, text in (
            ("semeval2013", "first context"),
            ("senseval3", "second context"),
        )
    ]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(tmp_path / "inventory.json", [])
    save(tmp_path / "selection-lock.json", {})
    save(
        tmp_path / "sealed-final-labels.json",
        {r["id"]: {"target": r["source"]} for r in rows},
    )
    loaded, _ = load(tmp_path, final=True)
    assert [r["target"] for r in loaded] == ["semeval2013", "senseval3"]
    rows[1]["id"] = rows[0]["id"]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Duplicate observation ID"):
        load(tmp_path)


def test_corpus_loader_rejects_context_collisions_and_missing_final_labels(tmp_path):
    from experiments.semantic.cycle4_corpus import save, validate_observations

    rows = [
        dict(
            id=str(i),
            context_id="same",
            document=str(i),
            text="text",
            split="evaluation",
        )
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="Context ID"):
        validate_observations(rows)
    for row in rows:
        row["context_id"] = row["id"]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(tmp_path / "inventory.json", [])
    save(tmp_path / "selection-lock.json", {})
    save(tmp_path / "sealed-final-labels.json", {"0": {"target": "a"}})
    with pytest.raises(ValueError, match="Final label IDs"):
        load(tmp_path, final=True)


def test_cached_representations_cannot_be_rebound_to_changed_input_identity():
    from experiments.semantic.cycle4_fit import Data
    from perception.contracts import digest

    data = Data.__new__(Data)
    data.extraction_items_hash = digest(["original text and spans"])
    metadata = dict(contracts=[{"output_width": 4}], ids=[0, 1])
    metadata["cache_key"] = digest(
        [
            data.extraction_items_hash,
            metadata["contracts"],
            metadata["ids"],
            "full",
            "float32-cache-v2",
        ]
    )
    data.validate_cache_binding(metadata)
    data.extraction_items_hash = digest(["changed text or spans"])
    with pytest.raises(ValueError, match="different observation inputs"):
        data.validate_cache_binding(metadata)


def test_cached_rank_subgroups_preserve_acceptable_senses_and_candidate_margins():
    inventory = [
        {"id": "a", "aliases": ["bank"]},
        {"id": "b", "aliases": ["bank"]},
        {"id": "c", "aliases": ["other"]},
    ]
    rows = [
        dict(id="0", expression="bank", target="a", targets=["a", "b"]),
        dict(id="1", expression="bank", target="b"),
        dict(id="2", expression="other", target=UNKNOWN),
    ]
    scores = np.array([[0.2, 0.8, 0.9], [0.6, 0.3, 0.7], [0.1, 0.2, 0.3]])
    ranked = rank_rows(scores, rows, inventory, True)
    subset = np.array([0, 1])
    actual = ranked_summary({k: v[subset] for k, v in ranked.items()}, rows[:2])
    assert actual == summary(scores[:2], rows[:2], inventory, True)
    assert ranked["correct"].tolist()[:2] == [1, 0]
    assert np.isnan(ranked["margin"][0])  # Both candidates are acceptable.
    assert ranked["margin"][1] == pytest.approx(-0.3)


def test_density_feature_averages_only_available_candidates():
    features = open_features(
        np.array([[0.6, 0.2, 0.9], [0.4, 0.3, 0.2]]),
        np.array([[True, True, False], [False, False, False]]),
    )
    assert features[0, 2] == pytest.approx(0.4)
    assert features[1, 2] == 0


def test_sense_balanced_expression_bootstrap_preserves_draw_multiplicity():
    from experiments.semantic.cycle4_metrics import interval

    values = np.array([0, 0.2, 0.4, 0.7, 1.0])
    rows = [
        dict(expression=str(expression), target=str(sense))
        for expression in range(5)
        for sense in range(2)
    ]
    actual = interval(
        np.repeat(values, 2), np.zeros(10), rows, "sense-balanced", "expression"
    )
    draws = np.random.default_rng(0).integers(5, size=(1000, 5))
    expected = values[draws].mean(1)
    assert actual["low"] == pytest.approx(np.quantile(expected, 0.025))
    assert actual["high"] == pytest.approx(np.quantile(expected, 0.975))
    assert actual["family6_low"] == pytest.approx(np.quantile(expected, 0.05 / 12))


def test_ridge_diagnostics_do_not_claim_isometry():
    from perception.transfer import PairedMoments, fit_moments

    x = np.random.default_rng(42).normal(size=(30, 4))
    linear, _, info = fit_moments(
        PairedMoments.from_arrays(x, x @ np.diag([1, 2, 3, 4])), ridge=0.1
    )
    assert not np.allclose(linear.T @ linear, np.eye(4))
    assert info["norm_preservation"] == "not constrained by ridge"
    assert info["orthogonality_error"] is None


def test_zero_compatibility_abstains_without_asserting_unknown_certainty():
    from experiments.semantic.cycle4_metrics import probability_summary

    inventory = [dict(id="a", aliases=["word"])]
    rows = [dict(target="a", expression="word")]
    ranked = rank_rows(np.zeros((1, 1)), rows, inventory, True)
    assert ranked["correct"][0] == 0
    assert ranked["mrr"][0] == 0
    posterior = np.array([[0.99, 0.01]])
    result = probability_summary(posterior, rows, inventory, decision_eligible=[False])
    assert result["known_commitment_coverage"] == 0
    assert result["zero_compatibility_abstentions"] == 1
    assert np.array_equal(posterior, [[0.99, 0.01]])


def contract(**kwargs):
    return RepresentationContract(
        "model", "revision", "tokenizer", 3, 3, 2, "mean", **kwargs
    )


def test_qwen_early_exit_preserves_intermediate_states_and_restores_final_norm():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from perception.representations import LocalEmbeddingEncoder

    torch.manual_seed(7)
    config = transformers.Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        pad_token_id=0,
    )
    encoder = LocalEmbeddingEncoder(
        "unused-local-fixture", replace(contract(), hidden_width=16, output_width=16)
    )
    encoder.model = transformers.Qwen3Model(config).eval()

    def tokenizer(texts, **kwargs):
        assert texts == ["a b c"]
        return dict(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
            offset_mapping=torch.tensor([[[0, 1], [2, 3], [4, 5]]]),
        )

    encoder.tokenizer = tokenizer
    rows = [dict(text="a b c", start=2, end=3)]
    complete = encoder.encode_records(rows, [(1, "mean"), (2, "mean"), (3, "mean")])
    original_norm = encoder.model.norm
    encoder.early_exit = True
    partial = encoder.encode_records(rows, [(1, "mean"), (2, "mean")])
    np.testing.assert_allclose(partial, complete[:2], atol=1e-7, rtol=0)
    final = encoder.encode_records(rows, [(3, "mean")])
    np.testing.assert_allclose(final, complete[2:], atol=1e-7, rtol=0)
    assert encoder.model.norm is original_norm
    encoder.encode_records(rows, [(1, "mean")])
    encoder.early_exit = False
    restored = encoder.encode_records(rows, [(3, "mean")])
    np.testing.assert_allclose(restored, complete[2:], atol=1e-7, rtol=0)
    assert len(encoder.model.layers) == 3 and encoder.model.norm is original_norm


def test_worker_deadline_covers_post_encoding_span_revision(monkeypatch):
    import asyncio

    from perception.context import ConservativeExtractor
    from perception.contracts import ContextualEmbedding, Message, SemanticSpace
    from perception.memory import ConceptMemory
    from perception.pipeline import PerceptionPipeline
    from perception.scheduling import Budget

    source = SemanticSpace("source", "fixture", "1", "mean", 2)
    target = replace(source, model_id="target")
    budget = Budget(30, 2)
    transform = Transformation(
        source.space_id, target.space_id, [[1, 0], [0, 1]], [0, 0], [0, 0], 1, "fixture"
    )
    original_apply = transform.apply

    def expiry_during_mapping(vectors, space):
        budget.started -= 100
        return original_apply(vectors, space)

    monkeypatch.setattr(transform, "apply", expiry_during_mapping)

    class Encoder:
        def encode_spans(self, context, spans):
            return [
                ContextualEmbedding(
                    s.span_id, s.span_id, source, [1, 0], context.context_id
                )
                for s in spans
            ]

    class Runner:
        async def call(self, component, method, args, current_budget):
            current_budget.reserve()
            return getattr(component, method)(*args)

        def close(self):
            pass

    async def scenario():
        pipeline = PerceptionPipeline(
            ConservativeExtractor(["bank", "river"]),
            ConceptMemory(),
            encoders=[Encoder()],
            transformations=[transform],
            semantic_spaces=[target],
            runner=Runner(),
            max_spans=2,
        )
        updates = [
            u
            async for u in pipeline.perceive(
                Message("m", "test", "source", "now", "bank river", "c"), [], budget
            )
        ]
        assert [u.stage for u in updates] == ["provisional", "suspended"]
        assert updates[-1].diagnostics["stop_reason"] == "deadline"
        assert len(pipeline.embeddings) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "field,value",
    [
        ("tokenizer_hash", "other"),
        ("precision", "float16"),
        ("instruction", "query: "),
        ("projection", "pca:hash"),
        ("causal", True),
        ("representation", "marked-target"),
        ("normalization", "l2"),
        ("output_width", 2),
    ],
)
def test_representation_identity_includes_every_semantic_operation(field, value):
    original = contract()
    assert replace(original, **{field: value}).space.space_id != original.space.space_id


def test_difference_requires_named_reference_and_keeps_affine_offset_out():
    with pytest.raises(ValueError):
        contract(representation="residual")
    transform = Transformation(
        "a", "b", [[1, 0], [0, 1], [0, 0]], [10, 20, 30], [-2, 8], 3, "train"
    )
    x, y = np.array([3.0, 4, 5]), np.array([7.0, 8, 9])
    assert np.allclose(
        apply_difference(transform, y - x, "a"),
        transform.apply(y, "a") - transform.apply(x, "a"),
    )
    with pytest.raises(ValueError):
        apply_difference(transform, y - x, "wrong")


@pytest.mark.parametrize(
    "normalization", ["none", "before-subtraction", "after-subtraction"]
)
def test_zero_context_change_is_explicitly_invalid(normalization):
    delta, valid = context_difference([[0, 0], [2, 4]], [[0, 0], [2, 4]], normalization)
    assert not valid.any()
    assert np.array_equal(delta, np.zeros((2, 2)))


def test_subtraction_normalizations_are_different_contracts():
    a, b = np.array([[2.0, 0]]), np.array([[0.0, 1]])
    before, _ = context_difference(a, b, "before-subtraction")
    after, _ = context_difference(a, b, "after-subtraction")
    assert not np.allclose(before, after)
    assert np.linalg.norm(after) == pytest.approx(1)
    with pytest.raises(ValueError):
        context_difference(a, [[np.nan, 0]])


def inventory():
    return [
        dict(id="a", aliases=["bank"]),
        dict(id="b", aliases=["bank"]),
        dict(id="c", aliases=["tree"]),
    ]


def rows():
    return [
        dict(id=str(i), expression="bank", concept=c, target=c, document=str(i))
        for i, c in enumerate(["a", "a", "a", "b"])
    ]


def test_primary_metric_weights_senses_not_frequency_and_excludes_monosemy():
    data = rows() + [
        dict(id="x", expression="tree", concept="c", target="c", document="x")
    ]
    scores = np.array([[2.0, 1, 0]] * 4 + [[0.0, 0, 2]])
    report = summary(scores, data, inventory(), True)
    assert report["known_accuracy"] == pytest.approx(0.8)
    assert report["sense_balanced_accuracy"] == pytest.approx(0.5)
    assert report["balanced_groups"] == dict(expressions=1, senses=2, observations=4)
    weights, _ = balanced_weights(data, np.ones(5, bool))
    assert weights[-1] == 0
    assert weights[3] == pytest.approx(0.5)


def test_multiple_gold_senses_and_empty_alias_candidates_are_handled():
    data = [
        dict(id="1", expression="bank", target="a", targets=["a", "b"], concept="a"),
        dict(id="2", expression="missing", target=UNKNOWN, concept="novel"),
    ]
    values = rank_rows([[0.0, 1, 9], [9.0, 8, 7]], data, inventory(), True)
    assert values["correct"][0] == 1
    assert values["ranks"][0] == 1
    assert values["best"][1] == 3
    assert np.isnan(values["mrr"][1])


def test_calibration_identity_and_empty_candidates_conserve_probability():
    data = rows() + [
        dict(id="u", expression="missing", target=UNKNOWN, concept="novel")
    ]
    scores = np.array(
        [[0.9, 0.1, 0], [0.8, 0.2, 0], [0.7, 0.3, 0], [0.1, 0.9, 0], [0.1, 0.1, 0.1]]
    )
    fitted = fit_calibration(scores, data, inventory(), True, "exact-policy")
    p = probabilities(scores, data, inventory(), fitted, "exact-policy")
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(1), 1)
    assert p[-1, -1] == 1
    with pytest.raises(ValueError):
        probabilities(scores, data, inventory(), fitted, "changed-inventory")
    tampered = dict(fitted, temperature=fitted["temperature"] + 1)
    with pytest.raises(ValueError, match="integrity"):
        probabilities(scores, data, inventory(), tampered, "exact-policy")


def test_selection_loader_cannot_open_sealed_labels_without_lock(tmp_path):
    (tmp_path / "rows.jsonl").write_text(
        json.dumps(dict(id="test", split="evaluation")) + "\n"
    )
    (tmp_path / "inventory.json").write_text("[]")
    (tmp_path / "sealed-final-labels.json").write_text(
        json.dumps({"test": {"target": "secret"}})
    )
    data, _ = load(tmp_path)
    assert "target" not in data[0]
    with pytest.raises(ValueError):
        load(tmp_path, final=True)


def packet(span="span", observation="o1", **kwargs):
    from perception.evidence import EvidencePacket

    return EvidencePacket(
        span,
        [observation],
        "source",
        "2026-12-01T00:00:00Z",
        {"a": 4.0, "b": 0.5, UNKNOWN: 1.0},
        "cal",
        observation,
        **kwargs,
    )


def test_packet_retirement_propagates_and_replay_cannot_resurrect_it():
    from perception.evidence import EvidenceLedger
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["cal"])
    first = packet()
    ledger.apply(first, ["a", "b"])
    second = packet("dependent", "o2", dependencies=[first.packet_id])
    ledger.apply(second, ["a", "b"])
    third = packet("transitive", "o3", dependencies=[second.packet_id])
    ledger.apply(third, ["a", "b"])
    unrelated = packet("unrelated", "o4")
    ledger.apply(unrelated, ["a", "b"])
    old_unrelated = memory.hypotheses["unrelated"]
    replacement = packet(observation="correction", retracts=[first.packet_id])
    result = ledger.apply(replacement, ["a", "b"])
    assert set(result["affected"]) == {"span", "dependent", "transitive"}
    assert set(result["retired"]) == {
        first.packet_id,
        second.packet_id,
        third.packet_id,
    }
    assert memory.hypotheses["unrelated"] == old_unrelated
    before = memory.snapshot()
    assert ledger.apply(first, ["a", "b"])["replay"]
    assert memory.snapshot() == before
    assert not memory.evidence[first.packet_id].active


def test_invalid_packet_transaction_is_atomic():
    from perception.evidence import EvidenceLedger
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["cal"])
    first = packet()
    ledger.apply(first, ["a", "b"])
    before = memory.snapshot()
    with pytest.raises(ValueError):
        ledger.apply(packet(observation="new", retracts=["missing"]), ["a", "b"])
    assert memory.snapshot() == before
    with pytest.raises(ValueError):
        ledger.apply(
            packet(
                observation="new",
                dependencies=[first.packet_id],
                retracts=[first.packet_id],
            ),
            ["a", "b"],
        )
    assert memory.snapshot() == before


def test_packet_restart_and_candidate_change_preserve_tombstones():
    from perception.evidence import EvidenceLedger
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["cal"])
    first = packet()
    ledger.apply(first, ["a", "b"])
    ledger.activate("span", ["a", "b", "c"])
    restored_memory = WorkingMemory.restore(json.loads(json.dumps(memory.snapshot())))
    restored = EvidenceLedger.restore(
        restored_memory, json.loads(json.dumps(ledger.snapshot()))
    )
    assert first.packet_id in restored.retired
    with pytest.raises(ValueError):
        restored.apply(
            packet("dependent", "next", dependencies=[first.packet_id]), ["a", "b"]
        )
    assert restored.apply(first, ["a", "b"])["replay"]
    assert restored_memory.candidates["span"] == ["a", "b", "c", UNKNOWN]


def test_packet_confidence_revision_invalidates_relation_without_probability_drift():
    from perception.contracts import RelationHypothesis
    from perception.evidence import EvidenceLedger
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["cal"])
    first = packet(likelihood_confidence=0.8)
    ledger.apply(first, ["a", "b"])
    before = [h.probability for h in memory.hypotheses["span"]]
    relation = RelationHypothesis(
        "r", "m", "span", "p", "other", {}, [], dependencies=["span"]
    )
    memory.add_relation(relation)
    second = packet(
        observation="o1", likelihood_confidence=0.2, retracts=[first.packet_id]
    )
    ledger.apply(second, ["a", "b"])
    assert np.allclose(before, [h.probability for h in memory.hypotheses["span"]])
    assert memory.relations["r"].status == "SUPERSEDED"
    assert memory.hypotheses["span"][0].evidence_confidence == pytest.approx(0.2)


def test_packet_keeps_source_reliability_separate_and_defensively_copies():
    from perception.evidence import EvidenceLedger
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, ["cal"])
    first = packet(source_reliability=0.01)
    identifier = first.packet_id
    ledger.apply(first, ["a", "b"])
    assert memory.evidence[identifier].confidence == 1.0
    first.likelihoods["a"] = 99
    assert ledger.packets[identifier].likelihoods["a"] == 4.0


def test_automatic_adapter_preserves_competing_references_and_scoped_uncertainty():
    from perception.contracts import Message, SemanticSpan
    from perception.evidence import QualifierCoreferenceAdapter

    message = Message(
        "m", "channel", "source", "time", "Actually it might not open.", "conversation"
    )
    spans = [
        SemanticSpan("door", "old", 0, 4, "door"),
        SemanticSpan("account", "old", 5, 12, "account"),
    ]
    result = QualifierCoreferenceAdapter().extract(message, spans)
    assert result["coreference_hypotheses"][0]["alternatives"] == ["account", "door"]
    assert result["coreference_hypotheses"][0]["unresolved"]
    assert result["polarity"] == "negative" and result["modality"] == "qualified"
    assert result["correction_cue"] and not result["calibrated"]


@pytest.mark.parametrize(
    "model,width",
    [
        ("text-embedding-3-small", 1536),
        ("text-embedding-3-large", 3072),
        ("gemini-embedding-2", 3072),
        ("embed-v5.0-pro", 2048),
        ("embed-v5.0-fast", 2048),
        ("voyage-4", 2048),
        ("jina-embeddings-v4", 2048),
    ],
)
def test_provider_contracts_validate_mocked_responses_without_network(model, width):
    import asyncio

    from perception.providers import ProviderAdapter

    calls = []

    async def transport(payload):
        calls.append(payload)
        vector = [0.1] * width
        if model.startswith("gemini"):
            return {"embedding": {"values": vector}}
        if model.startswith("embed-v"):
            return {"embeddings": {"float": [vector]}, "model": model}
        return {"model": model, "data": [{"index": 0, "embedding": vector}]}

    adapter = ProviderAdapter(model, width, "mock-run", transport=transport)
    one = asyncio.run(adapter.encode(["a public example"]))
    two = asyncio.run(adapter.encode(["a public example"]))
    assert one.shape == (1, width) and np.array_equal(one, two) and len(calls) == 1
    assert adapter.receipts[0]["mocked"]
    assert not adapter.receipts[0]["immutable_version_attested"]
    if model.startswith("gemini"):
        assert "task_type" not in calls[0]
        assert calls[0]["content"]["parts"][0]["text"].startswith(
            "task: search result | query:"
        )


def test_provider_requires_authorization_before_credentials_or_network():
    import asyncio

    from perception.providers import ProviderAdapter

    adapter = ProviderAdapter("text-embedding-3-small", 1536, "epoch")
    assert adapter.dry_run(["example"])["empirical_status"] == "NOT RUN"
    with pytest.raises(PermissionError):
        asyncio.run(adapter.encode(["example"]))
    assert adapter.requests == 0
    with pytest.raises(ValueError):
        ProviderAdapter("voyage-4", 128, "epoch")


def test_contextual_provider_preserves_document_and_chunk_boundaries():
    import asyncio

    from perception.providers import ProviderAdapter

    async def transport(payload):
        assert payload["enable_auto_chunk"] is False
        assert payload["inputs"] == [["first", "second"]]
        return {
            "model": "voyage-context-4",
            "data": [
                {
                    "index": 0,
                    "data": [
                        {"index": i, "text": s, "embedding": [float(i)] * 256}
                        for i, s in enumerate(["first", "second"])
                    ],
                }
            ],
        }

    adapter = ProviderAdapter(
        "voyage-context-4",
        256,
        "epoch",
        representation="contextual-chunk",
        transport=transport,
    )
    result = asyncio.run(adapter.encode([["first", "second"]]))
    assert result.shape == (2, 256) and result[1, 0] == 1
    with pytest.raises(ValueError):
        adapter.dry_run(["unsegmented"])


def test_provider_retries_are_quota_bounded_and_timeout_cancels_transport():
    import asyncio

    from perception.providers import ProviderAdapter, RetryableProviderError

    async def failed(payload):
        raise RetryableProviderError("temporary")

    adapter = ProviderAdapter(
        "text-embedding-3-small", 1536, "epoch", transport=failed, max_requests=1
    )
    with pytest.raises(RuntimeError, match="quota"):
        asyncio.run(adapter.encode(["example"]))
    assert adapter.requests == 1
    cancelled = []

    async def waiting(payload):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)

    adapter = ProviderAdapter(
        "text-embedding-3-small", 1536, "epoch", transport=waiting, timeout=0.01
    )
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(adapter.encode(["example"]))
    assert cancelled == [True]


def test_provider_rejects_bad_indices_dimensions_and_model_alias_change():
    from perception.providers import ProviderAdapter

    adapter = ProviderAdapter("text-embedding-3-small", 3, "epoch")
    for response in [
        {"data": [{"index": 1, "embedding": [1, 2, 3]}]},
        {"data": [{"index": 0, "embedding": [1, 2]}]},
        {"model": "unexpected", "data": [{"index": 0, "embedding": [1, 2, 3]}]},
    ]:
        with pytest.raises(ValueError):
            adapter.parse(response, ["example"])


def test_packet_mode_persists_through_actual_worker_restart(tmp_path):
    import asyncio
    from dataclasses import asdict

    from perception.calibration import Calibrator
    from perception.contracts import Message
    from perception.storage import SQLiteStore
    from perception.worker import run_worker

    calibrated = Calibrator(
        ["lexical", "unknown"], [1.0, 0.0], [], ["fixture-cal"], "worker-contract-only"
    )
    (tmp_path / "calibration.json").write_text(json.dumps(asdict(calibrated)))
    (tmp_path / "concepts.json").write_text(
        json.dumps([dict(concept_id="riverbank", aliases=["bank"])])
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                schema_version=1,
                database="state.db",
                encoders=[],
                calibration="calibration.json",
                concepts="concepts.json",
                packet_mode=True,
                budget_seconds=10,
                max_operations=1,
            )
        )
    )
    store = SQLiteStore(tmp_path / "state.db")
    for i, text in enumerate(("The bank is here.", "The bank is beside the water.")):
        store.enqueue(
            Message(str(i), "fixture", "speaker", "now", text, "conversation")
        )
        asyncio.run(run_worker(str(config), once=True))
        state = store.load_state("conversation")
        assert state["packet_ledger"]["calibration_ids"] == [calibrated.calibration_id]
        assert state["packet_ledger"]["packets"]
        assert all(
            p["source_id"] == "speaker" for p in state["packet_ledger"]["packets"]
        )
    assert store.status() == {"done": 2}
    store.close()


def test_development_thresholds_do_not_claim_success_from_zero_coverage():
    from experiments.semantic.cycle4_evaluate import decision_thresholds
    from experiments.semantic.cycle4_metrics import probability_summary

    inventory = [dict(id="a", aliases=["word"]), dict(id="b", aliases=["word"])]
    rows = [
        dict(id="x", expression="word", target="a"),
        dict(id="u", expression="word", target=UNKNOWN),
    ]
    p = np.array([[0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    thresholds = decision_thresholds(p, rows, inventory)
    assert not thresholds["development_known_risk_feasible"]
    result = probability_summary(
        p, rows, inventory, thresholds["known"], thresholds["unknown"]
    )
    assert result["known_commitment_coverage"] == 0
    assert result["selective_error"] is None


def test_single_candidate_calibration_has_finite_margin_features():
    from experiments.semantic.cycle4_metrics import open_features

    x = open_features(np.array([[0.5], [0.1]]), np.array([[True], [False]]))
    assert np.isfinite(x).all()
    assert x[1, 0] == 0


def test_calibration_metrics_count_boundary_bins_once_and_penalize_spurious_classes():
    from experiments.semantic.cycle4_metrics import probability_summary

    data = [dict(target="a", expression="bank")]
    boundary = probability_summary(np.array([[0.3, 0.3, 0.2, 0.2]]), data, inventory())
    assert boundary["ece"] == pytest.approx(0.7)
    result = probability_summary(
        np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05]]),
        data * 2,
        inventory(),
    )
    assert result["macro_f1_canonical_label"] == pytest.approx(1 / 3)


def test_fresh_authored_incremental_templates_keep_labels_out_of_encoding():
    from experiments.semantic.cycle4_incremental import fixtures

    rows, _ = fixtures()
    calibration_words = {r["expression"] for r in rows if r["split"] == "calibration"}
    evaluation_words = {r["expression"] for r in rows if r["split"] == "evaluation"}
    assert not calibration_words & evaluation_words
    for row in rows:
        assert row["text"][row["start"] : row["end"]] == row["expression"]
        if row["stage"] == "repeat":
            previous = next(
                r
                for r in rows
                if r["sequence"] == row["sequence"] and r["stage"] == "corroboration"
            )
            assert (
                row["text"] == previous["text"]
                and row["observation"] == previous["observation"]
            )


def test_experiment_calibration_cannot_read_sealed_final_labels(tmp_path):
    from experiments.semantic.cycle4_corpus import save
    from experiments.semantic.cycle4_evaluate import calibrate, evaluate
    from experiments.semantic.cycle4_fit import Data, centroid_references

    data = []
    labels = {}
    for split in ("train", "development", "calibration", "evaluation"):
        for i in range(12):
            target = ("a", "b", UNKNOWN)[i % 3]
            row = dict(
                id=f"{split}:{i}",
                split=split,
                expression="word",
                document=f"{split}:{i // 3}",
                source="semeval2013",
                target=target,
                concept=target,
            )
            if split == "evaluation":
                labels[row["id"]] = dict(
                    target=row.pop("target"), concept=row.pop("concept")
                )
            data.append(row)
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in data) + "\n")
    save(
        tmp_path / "inventory.json",
        [
            dict(id="a", expression="word", aliases=["word"]),
            dict(id="b", expression="word", aliases=["word"]),
        ],
    )
    save(
        tmp_path / "selection-lock.json",
        dict(
            selection_id="fixture-only",
            selected_views={str(m): [1, "mean"] for m in range(3)},
        ),
    )
    vectors = (
        np.random.default_rng(42).normal(size=(2, len(data) + 2, 4)).astype(np.float32)
    )
    for model in range(3):
        path = tmp_path / f"array-{model}.npy"
        np.save(path, vectors)
        save(
            tmp_path / f"full-{model}.json",
            dict(array=str(path), views=[[1, "mean"], [1, "cls"]], contracts=[{}, {}]),
        )
    centroid_references(Data(tmp_path))
    counts = np.array([4.0, 4.0])
    np.save(tmp_path / "references" / "lexical-counts.npy", counts)
    (tmp_path / "sealed-final-labels.json").write_text("DO NOT OPEN DURING CALIBRATION")
    calibrate(tmp_path)
    lock = json.loads((tmp_path / "calibration-lock.json").read_text())
    assert lock["final_labels_opened"] is False
    save(tmp_path / "sealed-final-labels.json", labels)
    evaluate(tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["tracks"]["source_disjoint"] == 12
    assert result["methods"]["native-0"]["method"]["target_query_passes"] == 0
    lock["methods"]["native-0:gated"]["thresholds"]["known"] = 0.123
    save(tmp_path / "calibration-lock.json", lock)
    with pytest.raises(ValueError, match="integrity"):
        evaluate(tmp_path)
