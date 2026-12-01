import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from experiments.semantic.progressive_corpus import build_progressive_corpus
from experiments.semantic.research_cycle import (
    build_context,
    examples_from_scores,
    predict,
)
from perception.alignment import alignment_quality
from perception.calibration import (
    Calibrator,
    fit_calibrator,
    fit_regularized_calibrator,
    relative_features,
)
from perception.context import assemble_context
from perception.contracts import (
    UNKNOWN,
    Evidence,
    Message,
    RelationHypothesis,
    digest,
    record,
)
from perception.evaluation import (
    paired_group_interval,
    selective_risk,
    soft_target_metrics,
)
from perception.memory import WorkingMemory


def evidence(
    identifier, values=None, observations=("m1",), group="context", confidence=0.8
):
    return Evidence(
        identifier,
        "mention",
        "contextual",
        values or {"a": 4.0, "b": 0.25, UNKNOWN: 0.1},
        confidence,
        group,
        "test-calibration",
        list(observations),
    )


def probabilities(memory):
    return {h.candidate_concept_id: h.probability for h in memory.hypotheses["mention"]}


def test_context_snapshot_replacement_has_no_transient_prior_or_invalidation():
    memory = WorkingMemory()
    memory.replace_evidence(evidence("first"), ["a", "b"])
    before, version = probabilities(memory), memory.version
    memory.add_relation(
        RelationHypothesis(
            "dependent", "m1", "mention", "test", "object", {}, ["first"], ["mention"]
        )
    )
    memory.replace_evidence(evidence("next", observations=("m1", "m2")))
    assert probabilities(memory) == before
    assert memory.version == version
    assert memory.relations["dependent"].status == "ACTIVE"
    assert sum(e.active for e in memory.evidence.values()) == 1


def test_context_correction_revises_exactly_once_and_survives_checkpoint():
    memory = WorkingMemory()
    memory.replace_evidence(evidence("first"), ["a", "b"])
    before = memory.version
    memory.replace_evidence(
        evidence(
            "corrected", {"a": 0.25, "b": 4, UNKNOWN: 0.1}, observations=("m1", "m2")
        )
    )
    assert memory.version == before + 1
    assert probabilities(memory)["b"] > probabilities(memory)["a"]
    restored = WorkingMemory.restore(json.loads(json.dumps(memory.snapshot())))
    assert probabilities(restored) == probabilities(memory)
    assert not restored.evidence["first"].active


def test_duplicate_packet_cannot_overweight_conflicting_correlated_evidence():
    memory = WorkingMemory()
    memory.activate("mention", ["a", "b"])
    memory.add_evidence(evidence("supports-a"))
    memory.add_evidence(evidence("supports-b", {"a": 0.25, "b": 4, UNKNOWN: 0.1}))
    before = probabilities(memory)
    for i in range(10):
        memory.add_evidence(evidence("repeat-a-" + str(i)))
    assert probabilities(memory) == pytest.approx(before)
    # Likelihood ratios are equivalent up to a shared scalar.
    memory.add_evidence(evidence("scaled-copy", {"a": 40, "b": 2.5, UNKNOWN: 1.0}))
    assert probabilities(memory) == pytest.approx(before)


def test_declared_independent_observations_can_accumulate_but_retraction_removes_them():
    memory = WorkingMemory()
    memory.activate("mention", ["a", "b"])
    memory.add_evidence(
        evidence("first", observations=("observation-1",), group="independent-1")
    )
    first = probabilities(memory)["a"]
    memory.add_evidence(
        evidence("second", observations=("observation-2",), group="independent-2")
    )
    assert probabilities(memory)["a"] > first
    memory.retract("second", "source withdrew its observation")
    assert probabilities(memory)["a"] == pytest.approx(first)


def test_candidate_set_change_retires_incompatible_likelihood_vectors():
    memory = WorkingMemory()
    memory.replace_evidence(evidence("first"), ["a", "b"])
    memory.activate("mention", ["a", "b", "new"])
    assert not memory.evidence["first"].active
    assert probabilities(memory)["new"] == pytest.approx(0.8 / 3)


def test_confidence_only_revision_invalidates_dependent_grounding():
    memory = WorkingMemory()
    memory.replace_evidence(evidence("first", confidence=0.9), ["a", "b"])
    memory.add_relation(
        RelationHypothesis(
            "dependent", "m1", "mention", "test", "object", {}, ["first"], ["mention"]
        )
    )
    memory.replace_evidence(evidence("less-reliable", confidence=0.1))
    assert memory.relations["dependent"].status == "SUPERSEDED"


def test_explicit_replay_keeps_context_and_offsets_without_dropping_the_source_envelope():
    first = Message("first", "test", "source", "now", "A café 🐆.", "conversation")
    clue = replace(first, message_id="clue", content="A second observation.")
    replay = replace(
        clue, message_id="replay", provenance={"repeats_message_id": "clue"}
    )
    original = assemble_context(clue, [first])
    repeated = assemble_context(replay, [first, clue])
    assert repeated.context_id == original.context_id
    assert repeated.text == original.text
    assert repeated.locate("replay", 0, len(clue.content)) == repeated.locate(
        "clue", 0, len(clue.content)
    )
    assert repeated.provenance["observation_ids"] == ["first", "clue"]
    assert "replay" in repeated.message_ids


@pytest.mark.parametrize("mode", ["missing", "mismatch", "cycle"])
def test_invalid_replay_provenance_is_rejected(mode):
    first = Message("first", "test", "source", "now", "text", "conversation")
    replay = replace(
        first, message_id="replay", provenance={"repeats_message_id": "first"}
    )
    recent = [first]
    if mode == "missing":
        recent = []
    elif mode == "mismatch":
        replay = replace(replay, content="different")
    else:
        recent = [replace(first, provenance={"repeats_message_id": "replay"})]
    with pytest.raises(ValueError, match="Replay|replay"):
        assemble_context(replay, recent)


def test_identical_text_without_replay_provenance_is_not_silently_deleted():
    first = Message("first", "test", "source", "now", "Alarm!", "conversation")
    second = replace(first, message_id="second", timestamp="later")
    assert assemble_context(second, [first]).text == "Alarm!\nAlarm!"


def calibration_rows(count=30):
    rows = []
    for i in range(count):
        sign = 1 if i % 2 else -1
        rows.append(
            {
                "id": str(i),
                "target": {"a" if sign == 1 else "b": 1.0},
                "candidates": {
                    "a": {"score": 0.8 + sign * 0.002, "lexical": 1},
                    "b": {"score": 0.8 - sign * 0.002, "lexical": 1},
                    UNKNOWN: {"unknown": 1},
                },
            }
        )
    return rows


def test_standardized_solver_resolves_small_score_differences_on_separate_examples():
    rows = calibration_rows()
    legacy = fit_calibrator(rows[:20], ["score", "unknown"])
    model = fit_regularized_calibrator(
        rows[:20], ["score", "unknown"], regularization=0.001
    )
    # Relative score features remove the shared .8 offset, making the useful scale explicit.
    relative = [
        {**row, "candidates": relative_features(row["candidates"])} for row in rows
    ]
    relative_model = fit_regularized_calibrator(
        relative[:20],
        ["relative_score", "unknown"],
        regularization=0.01,
        feature_schema="relative-v1",
    )
    old_loss = soft_target_metrics(
        [predict(row, legacy) for row in rows[20:]],
        [row["target"] for row in rows[20:]],
    )["cross_entropy"]
    new_loss = soft_target_metrics(
        [predict(row, relative_model) for row in relative[20:]],
        [row["target"] for row in relative[20:]],
    )["cross_entropy"]
    assert new_loss < old_loss / 2
    assert model.fit_metadata["converged"] and relative_model.fit_metadata["converged"]
    assert model.fit_metadata["gradient_max"] <= 1e-8


def test_soft_ambiguity_is_not_trained_as_an_unknown_concept():
    rows = [
        {
            "id": str(i),
            "target": {"a": 0.5, "b": 0.5},
            "candidates": {
                "a": {"score": 0.8},
                "b": {"score": 0.8},
                UNKNOWN: {"unknown": 1},
            },
        }
        for i in range(10)
    ]
    model = fit_regularized_calibrator(rows, ["score", "unknown"], regularization=0.01)
    result = predict(rows[0], model)
    assert result["a"] == pytest.approx(result["b"])
    assert result[UNKNOWN] < 0.05
    assert max(result.values()) < 0.8


def test_calibration_preprocessing_and_prior_roundtrip_and_v1_identity():
    rows = calibration_rows()
    model = fit_regularized_calibrator(rows, ["score", "unknown"], unknown_prior=0.35)
    restored = Calibrator(**json.loads(json.dumps(record(model))))
    assert restored.likelihoods(rows[0]["candidates"]) == model.likelihoods(
        rows[0]["candidates"]
    )
    assert restored.unknown_prior == 0.35
    legacy = fit_calibrator(rows, ["score", "unknown"])
    original = {
        key: record(legacy)[key]
        for key in (
            "feature_names",
            "weights",
            "training_ids",
            "calibration_ids",
            "domain",
            "version",
            "required_space_ids",
            "candidate_policy",
        )
    }
    assert legacy.calibration_id == "calibration:" + digest(original)
    assert (
        fit_calibrator(rows, ["score", "unknown"], unknown_prior=0.35).unknown_prior
        == 0.35
    )


def test_v2_artifact_rejects_an_unregistered_alignment_path():
    model = fit_regularized_calibrator(calibration_rows(), ["score", "unknown"])
    model.required_space_ids = ["native"]
    model.required_transformation_ids = ["verified-map"]
    candidates = calibration_rows()[0]["candidates"]
    assert model.supports(candidates, ["native"], ["verified-map"])
    assert not model.supports(candidates, ["native"], ["different-map"])


def test_relative_features_do_not_depend_on_candidate_insertion_order_or_duplicate_identical_models():
    scores = {
        "a": {"view:0": 0.6, "view:1": 0.6, "lexical": 1},
        "b": {"view:0": 0.2, "view:1": 0.2, "lexical": 1},
        UNKNOWN: {},
    }
    forward = relative_features(scores)
    reverse = relative_features(dict(reversed(list(scores.items()))))
    assert forward == reverse
    assert forward["a"]["relative_score"] == pytest.approx(0.2)
    assert forward[UNKNOWN]["unknown_disagreement"] == 0


def test_group_bootstrap_resamples_expressions_not_individual_stages():
    result = paired_group_interval(
        [1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 0.0, 0.0], ["a", "a", "b", "b"]
    )
    assert result["groups"] == 2 and result["mean_difference"] == 2
    assert result["low"] == 1 and result["high"] == 3
    zero = paired_group_interval([1, 2], [1, 2], ["a", "b"])
    assert zero["low"] == zero["high"] == 0


def test_selective_decision_does_not_count_unknown_as_a_known_commitment():
    metrics = selective_risk(
        [{UNKNOWN: 0.9, "a": 0.1}, {UNKNOWN: 0.1, "a": 0.9}], [UNKNOWN, "a"], [0.8]
    )
    assert metrics == [
        {"threshold": 0.8, "known_coverage": 0.5, "known_risk": 0.0, "accepted": 1}
    ]


def test_alignment_quality_detects_wrong_senses_and_hub_collapse():
    target = np.eye(4)
    perfect = alignment_quality(
        target, target, ["a", "b", "c", "d"], ["x", "x", "y", "y"], k=2
    )
    collapsed = alignment_quality(
        np.repeat(target[:1], 4, axis=0),
        target,
        ["a", "b", "c", "d"],
        ["x", "x", "y", "y"],
        k=2,
    )
    assert perfect["recall_at_1"] == 1
    assert collapsed["largest_target_hub_fraction"] == 1
    assert collapsed["same_expression_wrong_sense_rate"] > 0


def test_progressive_corpus_splits_and_canonical_replays():
    rows, _ = build_progressive_corpus()
    groups = {
        split: {r["expression"] for r in rows if r["split"] == split}
        for split in ("calibration", "evaluation")
    }
    assert not groups["calibration"] & groups["evaluation"]
    assert len(rows) == 180
    by_id = {r["id"]: r for r in rows}
    for row in rows:
        if row["stage"] == "repeat":
            previous = by_id[row["sequence_id"] + ":additional_clue"]
            assert build_context(row)[0].text == build_context(previous)[0].text
            assert (
                build_context(row, raw_repeat=True)[0].text
                != build_context(previous)[0].text
            )
        if row["stage"] in {"ambiguous", "conflict"}:
            assert UNKNOWN not in row["target"] and len(row["target"]) == 2


def test_candidate_features_never_read_gold_stage_or_target():
    rows, inventory = build_progressive_corpus()
    scores = [np.zeros((len(rows), len(inventory)))]
    original = examples_from_scores(rows, inventory, scores)
    mutated = examples_from_scores(
        [{**r, "target": {UNKNOWN: 1.0}, "stage": "fake"} for r in rows],
        inventory,
        scores,
    )
    assert [r["candidates"] for r in original] == [r["candidates"] for r in mutated]


def test_standardized_calibration_cli_and_training_overlap_guard(tmp_path):
    examples, output, training_ids = (
        tmp_path / "examples.json",
        tmp_path / "model.json",
        tmp_path / "training.json",
    )
    examples.write_text(json.dumps(calibration_rows(10)))
    training_ids.write_text(json.dumps(["unrelated-training-observation"]))
    command = [
        sys.executable,
        "-m",
        "perception",
        "calibrate",
        str(examples),
        "--features",
        "score",
        "unknown",
        "--domain",
        "test-fixture",
        "--output",
        str(output),
        "--standardize",
        "--training-ids",
        str(training_ids),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=10)
    artifact = Calibrator(**json.loads(output.read_text()))
    assert artifact.version == 2 and artifact.fit_metadata["converged"]
    training_ids.write_text(json.dumps(["0"]))
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert rejected.returncode != 0 and "separate from training" in rejected.stderr


def test_ingestion_accepts_explicit_replay_provenance(tmp_path, monkeypatch):
    from perception.integration import capture
    from perception.storage import SQLiteStore

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema_version": 1, "database": "store.db"}))
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(config))
    capture(
        "test", "observation", message_id="original", conversation_id="conversation"
    )
    capture(
        "test",
        "observation",
        message_id="copy",
        conversation_id="conversation",
        provenance={"repeats_message_id": "original"},
    )
    store = SQLiteStore(tmp_path / "store.db")
    try:
        first, token = store.claim()
        store.finish(first.message_id, token)
        copy, _ = store.claim()
        assert copy.provenance["repeats_message_id"] == "original"
        context = assemble_context(copy, [first])
        assert context.text == "observation" and context.provenance[
            "observation_ids"
        ] == ["original"]
    finally:
        store.close()
