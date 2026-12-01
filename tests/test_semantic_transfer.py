import json

import numpy as np
import pytest

from experiments.semantic.cycle3_corpus import (
    base_split,
    bucket,
    deduplicate,
    nested_order,
    validate_manifest,
)
from experiments.semantic.cycle3_extract import span_indices
from perception.alignment import TransformationRegistry, fit_alignment
from perception.contracts import ContextualEmbedding, SemanticSpace, record
from perception.transfer import (
    PairedMoments,
    TransferMemory,
    TransformationGraph,
    affine_transformation,
    fit_moments,
    pca_basis,
)


def problem(n=80, d=6):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, d)) + 100
    r = np.linalg.qr(rng.normal(size=(d, d)))[0]
    y = x @ r + np.arange(d)
    return x, y, r


def test_streaming_moments_preserve_large_offset_covariance():
    x, y, _ = problem()
    x += 1e6
    y -= 1e6
    stats = PairedMoments.from_arrays(x, y, 7)
    assert np.allclose(stats.xy, (x - x.mean(0)).T @ (y - y.mean(0)), atol=1e-6)
    assert np.allclose(stats.mean_x, x.mean(0))


def test_full_width_fit_matches_existing_row_vector_solver():
    x, y, r = problem()
    a, b, info = fit_moments(PairedMoments.from_arrays(x, y, 11))
    old = fit_alignment(x, y, "a", "b", centered=True)
    assert np.allclose(x @ a + b, old.apply(x, "a"))
    assert np.allclose(a, r)
    assert info["uniquely_identified"]
    assert info["orthogonality_error"] < 1e-10


def test_rank_deficient_square_svd_is_not_identified():
    x, y, _ = problem(n=4, d=8)
    a, _, info = fit_moments(PairedMoments.from_arrays(x, y))
    assert a.shape == (8, 8)
    assert info["cross_covariance"]["rank"] <= 3
    assert info["rank_deficient"] and not info["uniquely_identified"]


def test_reflection_and_proper_rotation_are_distinct():
    x, _, _ = problem()
    y = x.copy()
    y[:, 0] *= -1
    stats = PairedMoments.from_arrays(x, y)
    reflected = fit_moments(stats)
    proper = fit_moments(stats, proper=True)
    assert reflected[2]["determinant"] == pytest.approx(-1)
    assert proper[2]["determinant"] == pytest.approx(1)
    assert proper[2]["training_rmse"] > reflected[2]["training_rmse"]


@pytest.mark.parametrize("scaling", ["norm", "least-squares"])
def test_positive_scaling_and_affine_composition(scaling):
    x, y, _ = problem()
    a, b, info = fit_moments(PairedMoments.from_arrays(x, 3 * y), scaling=scaling)
    assert info["scale"] == pytest.approx(3)
    t = affine_transformation(a, b, "a", "b", "training", "full-width")
    inverse = affine_transformation(
        np.linalg.inv(a), -b @ np.linalg.inv(a), "b", "a", "training", "inverse"
    )
    assert np.allclose(t.then(inverse).apply(x, "a"), x)


def test_rectangular_preservation_direction_and_invalid_proper():
    x, y, _ = problem()
    stats = PairedMoments.from_arrays(x[:, :3], y)
    a, _, info = fit_moments(stats)
    assert np.allclose(a @ a.T, np.eye(3))
    assert info["norm_preservation"] == "source"
    with pytest.raises(ValueError):
        fit_moments(stats, proper=True)


def test_pca_training_only_heldout_energy_can_be_low():
    x = np.array([[0, 0], [1, 0], [2, 0]], float)
    center, basis, values = pca_basis(x, 1)
    heldout = np.array([[1, 10]], float)
    assert np.sum(((heldout - center) @ basis) ** 2) == 0
    assert values[0] > 0


def test_full_width_registry_roundtrip_and_integrity(tmp_path):
    x, y, _ = problem()
    a, b, info = fit_moments(PairedMoments.from_arrays(x, y))
    t = affine_transformation(a, b, "a", "b", "training", "orthogonal", info)
    registry = TransformationRegistry(tmp_path)
    key = registry.register(t)
    assert np.allclose(registry.get(key).apply(x, "a"), y)
    path = next(tmp_path.glob("*.json"))
    payload = json.loads(path.read_text())
    payload["target_center"][0] += 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="integrity"):
        registry.get(key)


def test_single_source_transfer_has_no_target_query_dependency():
    space = SemanticSpace("source", "pinned", "6", "mean", 3, normalization="none")
    embedding = ContextualEmbedding(
        "e", "span", space, [1.0, 0.0, 0.0], "context", {"observation_ids": ["m1"]}
    )
    t = affine_transformation(
        np.eye(3), np.zeros(3), space.space_id, "target", "train", "identity"
    )
    memory = TransferMemory("target", ["known", "other"], np.eye(3)[:2], "definitions")
    before = record(embedding)
    answer = memory.query(embedding, t)
    assert max(answer["scores"], key=answer["scores"].get) == "known"
    assert answer["observation_ids"] == ["m1"]
    assert not answer["independent_evidence"]
    assert answer["query_encoder_passes"] == 0
    assert record(embedding) == before
    wrong = affine_transformation(
        np.eye(3), np.zeros(3), "wrong", "target", "train", "identity"
    )
    with pytest.raises(ValueError):
        memory.query(embedding, wrong)


def graph():
    result = TransformationGraph()
    for a, b in [("a", "b"), ("b", "c"), ("a", "c"), ("c", "a")]:
        t = affine_transformation(np.eye(2), np.ones(2), a, b, "train", "test")
        result.add(t, "dev", 0.9, [0.8, 1.0], 1.0)
    return result


def test_paths_require_complete_validation_not_edge_accuracy_product():
    g = graph()
    with pytest.raises(ValueError):
        g.select("a", "c", "dev")
    g.validate_path(["a", "c"], 0.8, "dev", "development")
    g.validate_path(["a", "b", "c"], 0.7, "dev", "development")
    assert g.select("a", "c", "dev") == ("a", "c")
    assert g.paths("a", "c", 1) == [("a", "c")]
    assert np.allclose(g.compose(["a", "b", "c"]).apply([0, 0], "a"), [2, 2])
    with pytest.raises(ValueError):
        g.compose(["a", "c", "a"])


def test_changed_edge_invalidates_path_validation():
    g = graph()
    g.validate_path(["a", "c"], 0.8, "dev", "development")
    changed = affine_transformation(
        np.eye(2), np.zeros(2), "a", "c", "new-train", "test"
    )
    g.add(changed, "dev", 0.95, [0.9, 1], 1)
    with pytest.raises(ValueError):
        g.select("a", "c", "dev")


def test_nested_samples_are_document_grouped_and_repeatable():
    rows = [{"id": str(i), "document": str(i // 3)} for i in range(30)]
    order = nested_order(rows, 0)
    assert order == nested_order(rows, 0) and order != nested_order(rows, 1)
    assert len({rows[i]["document"] for i in order[:3]}) == 1
    assert base_split("br-j01", "j") == "evaluation"


def test_exact_and_cross_partition_near_duplicate_exclusion():
    text = "one two three four five six seven eight nine ten eleven twelve"
    contexts = [
        {"context_id": "a", "split": "train", "text": text},
        {"context_id": "b", "split": "evaluation", "text": text.upper()},
        {"context_id": "c", "split": "evaluation", "text": text + " thirteen"},
    ]
    kept, counts = deduplicate(contexts)
    assert len(kept) == 1
    assert counts == {"exact": 1, "cross_split_near": 1}


def test_manifest_rejects_reserved_and_document_leakage():
    expression = next(str(i) for i in range(1000) if bucket(str(i), 40) == 0)
    row = {
        "id": "a",
        "document": "doc",
        "context_hash": "h",
        "split": "train",
        "expression": expression,
        "concept": "concept",
    }
    with pytest.raises(ValueError, match="Held-out"):
        validate_manifest([row])
    first = row | {"split": "evaluation"}
    second = first | {"id": "b", "split": "calibration"}
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest([first, second])


def test_offset_pooling_rejects_partial_and_empty_coverage():
    assert span_indices([(0, 0), (0, 3), (4, 7)], 0, 7, "one two") == [1, 2]
    with pytest.raises(ValueError):
        span_indices([(0, 3)], 0, 7, "one two")
    with pytest.raises(ValueError):
        span_indices([], 0, 3, "one")


def test_unknown_auc_ties_and_perfect_separation():
    from experiments.semantic.cycle3_metrics import binary_metrics

    assert binary_metrics([0.5, 0.5], [True, False])["auroc"] == 0.5
    perfect = binary_metrics([0.8, 0.9, 0.1, 0.2], [True, True, False, False])
    assert perfect == {"auroc": 1.0, "average_precision": 1.0}
    assert binary_metrics([0.1], [False])["auroc"] is None


def test_paired_bootstrap_preserves_groups_and_exact_replay():
    from experiments.semantic.cycle3_metrics import paired_interval

    same = paired_interval([1, 0.5, 0], [1, 0.5, 0], ["doc1", "doc1", "doc2"])
    assert same["difference"] == same["low"] == same["high"] == 0
    assert same["groups"] == 2


def test_calibration_identity_masking_and_normalized_open_set():
    from experiments.semantic.cycle3_metrics import (
        fit_temperature,
        probabilities,
        probability_summary,
        rank_summary,
    )
    from perception.contracts import UNKNOWN

    names = [
        str(i)
        for i in range(100)
        if bucket(str(i), 50) != 0 and bucket(str(i), 40) != 0
    ][:2]
    inventory = [{"id": n, "aliases": [n]} for n in names]
    rows = [
        {
            "id": str(i),
            "target": names[i % 2] if i < 6 else UNKNOWN,
            "candidate_ids": names,
        }
        for i in range(8)
    ]
    scores = np.array([[0.9, 0.1], [0.1, 0.9]] * 3 + [[0.1, 0.1], [0.15, 0.15]])
    fit = fit_temperature(scores, rows, inventory, False, "locked-identity")
    p = probabilities(scores, rows, inventory, fit, "locked-identity")
    assert np.allclose(p.sum(1), 1) and np.isfinite(p).all()
    assert probability_summary(p, rows, inventory)["unknown_recall"] == 1
    assert rank_summary(scores, rows, inventory)["known_accuracy"] == 1
    with pytest.raises(ValueError, match="mismatch"):
        probabilities(scores, rows, inventory, fit, "another-map")


def test_gating_never_changes_unknown_gold_to_a_known_candidate():
    from experiments.semantic.cycle3_metrics import retrieval_rows
    from perception.contracts import UNKNOWN

    rows = [
        {"target": "b", "candidate_ids": ["a"]},
        {"target": UNKNOWN, "candidate_ids": []},
    ]
    inventory = [{"id": "a"}, {"id": "b"}]
    result = retrieval_rows(np.array([[0.8, 0.9], [0.7, 0.1]]), rows, inventory, True)
    assert result["mrr"][0] == 0
    assert not result["known"][1]


def test_native_encoder_raw_mode_is_explicit_and_defaults_stay_normalized():
    from perception.encoders import TransformerEncoder

    default = TransformerEncoder("test", "a" * 40)
    raw = TransformerEncoder(
        "test", "a" * 40, normalization="none", preprocessing="cycle3-v1"
    )
    assert (
        default.normalization == "l2" and default.preprocessing == "unaltered-text-v1"
    )
    assert raw.normalization == "none"
    with pytest.raises(ValueError):
        TransformerEncoder("test", "a" * 40, normalization="automatic")


def test_atomic_correction_retracts_disjoint_clues_without_prior_reset():
    from perception.contracts import UNKNOWN, Evidence
    from perception.memory import WorkingMemory

    memory = WorkingMemory()
    candidates = ["a", "b", UNKNOWN]
    memory.activate("mention", candidates)
    for i in range(2):
        memory.add_evidence(
            Evidence(
                str(i),
                "mention",
                "clue",
                {"a": 5.0, "b": 0.1, UNKNOWN: 0.1},
                0.5,
                str(i),
                "cal",
                [str(i)],
            )
        )
    before = memory.version
    correction = Evidence(
        "correction",
        "mention",
        "clue",
        {"a": 0.1, "b": 5.0, UNKNOWN: 0.1},
        0.5,
        "new",
        "cal",
        ["new"],
    )
    memory.replace_evidence(correction, candidates, retract_ids=["0", "1"])
    assert memory.version == before + 1
    assert {k for k, v in memory.evidence.items() if v.active} == {"correction"}
    assert (
        max(
            memory.hypotheses["mention"], key=lambda h: h.probability
        ).candidate_concept_id
        == "b"
    )
    restored = WorkingMemory.restore(memory.snapshot())
    assert restored.evidence["0"].active is False
    before = memory.snapshot()
    with pytest.raises(ValueError):
        memory.replace_evidence(correction, candidates, retract_ids=["missing"])
    assert memory.snapshot() == before


def test_incremental_diagnostic_preserves_replay_with_separate_calibration():
    from experiments.semantic.cycle3_diagnostics import (
        incremental_packets,
        incremental_predictions,
    )
    from experiments.semantic.progressive_corpus import build_progressive_corpus
    from experiments.semantic.research_cycle import (
        examples_from_scores,
        fit_on_calibration,
    )

    rows, inventory = build_progressive_corpus()
    scores = np.random.default_rng(7).normal(size=(len(rows), len(inventory)))
    examples = examples_from_scores(rows, inventory, [scores], "legacy-v1")
    calibration = [
        e
        for e, r in zip(examples, rows)
        if r["split"] == "calibration" and r["stage"] not in {"ambiguous", "repeat"}
    ]
    model, _ = fit_on_calibration(calibration, "legacy-v1", [])
    packets = incremental_packets(rows)
    predictions = incremental_predictions(rows, examples, model, packets)
    for i, row in enumerate(rows):
        if row["stage"] == "repeat":
            previous = next(
                j
                for j, r in enumerate(rows)
                if r["sequence_id"] == row["sequence_id"]
                and r["stage"] == "additional_clue"
            )
            assert predictions[i] == predictions[previous]
    assert all(p["conditioning_alias_is_evidence"] is False for p in packets)


def test_pooled_vector_provenance_uses_canonical_observations_on_replay():
    from perception.context import assemble_context, span
    from perception.contracts import Message
    from perception.encoders import EncodedContext, pool_span

    original = Message("original", "test", "source", "now", "bank", "conversation")
    replay = Message(
        "replay",
        "test",
        "source",
        "later",
        "bank",
        "conversation",
        {"repeats_message_id": "original"},
    )
    context = assemble_context(replay, [original])
    space = SemanticSpace("test", "revision", "1", "mean", 2)
    encoded = EncodedContext(context, [(0, 4)], np.array([[1.0, 0.0]]), space)
    value = pool_span(encoded, span(replay, 0, 4))
    assert value.provenance["observation_ids"] == ["original"]
    assert value.vector == [1.0, 0.0]
