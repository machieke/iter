"""Configuration, bounded runtime and blinded-review contract regressions."""

import copy
import json
import time
from pathlib import Path
import pytest
from perception.annotation_review import (
    blank_labels,
    SECTIONS,
    text_hash,
    validate,
    validate_collection,
    blind_prefix,
    evaluate_native,
)
from perception.atomspace import AtomSpace
from perception.integrated_profile import load_profile, publish_profile, read_profile
from perception.integrated_runtime import NativeReadback, enqueue
from perception.atom_service import AtomClient
from perception.contracts import Message
from experiments.semantic.cycle14_runtime import configuration, RUNTIME


@pytest.fixture
def config(tmp_path):
    return configuration(tmp_path)


def test_profile_paths_are_independent_of_cwd(config, tmp_path, monkeypatch):
    expected = load_profile(config)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    actual = load_profile(config)
    assert expected["id"] == actual["id"]
    assert actual["paths"]["selector"].is_absolute()


@pytest.mark.parametrize(
    "bad",
    [
        {"unknown": True},
        {"atomspace": {"cycle14": True, "selector": "none"}},
        {"budget_seconds": float("nan")},
        {"max_operations": 0},
        {"max_pending": 3.5},
    ],
)
def test_invalid_requested_profile_fails_before_work(config, bad):
    config.update(bad)
    with pytest.raises(ValueError):
        load_profile(config)


def altered(config, tmp_path, change):
    p = Path(config["integrated_profile"])
    data = json.loads(p.read_text())
    for value in data["artifacts"].values():
        value["path"] = str((p.parent / value["path"]).resolve())
    change(data)
    new = tmp_path / "profile.json"
    new.write_text(json.dumps(data))
    config["integrated_profile"] = str(new)


@pytest.mark.parametrize(
    "kind", ["hash", "missing", "bounds", "representation", "unknown"]
)
def test_incompatible_assets_and_contracts_never_fallback(config, tmp_path, kind):
    def change(d):
        if kind == "hash":
            d["artifacts"]["selector"]["sha256"] = "0" * 64
        elif kind == "missing":
            d["artifacts"].pop("predicate")
        elif kind == "bounds":
            d["pipeline"]["selected_budget"] = 32
        elif kind == "representation":
            d["encoder"]["layer"] = "23"
        else:
            d["encoder"]["magic"] = True

    altered(config, tmp_path, change)
    with pytest.raises(ValueError):
        load_profile(config)


def test_native_readback_uses_executed_identity_without_loading_models(
    config, tmp_path, monkeypatch
):
    profile = load_profile(config)
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        monkeypatch.setattr(
            "perception.integrated_profile.load_profile",
            lambda *_: (_ for _ in ()).throw(AssertionError("read loaded model")),
        )
        assert read_profile(space)["id"] == profile["id"]
        assert NativeReadback(space).current_claims("empty") == []
        assert not space.atoms("Support")


def test_native_profile_mismatch_is_explicit(config, tmp_path):
    profile = load_profile(config)
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        with pytest.raises(ValueError, match="PROFILE_CHANGE"):
            publish_profile(space, dict(profile, id="different"))


def test_aggregate_rpc_deadline_prevents_another_call(tmp_path):
    client = AtomClient(tmp_path / "absent.sock", deadline=time.monotonic() - 0.01)
    with pytest.raises(TimeoutError, match="Aggregate"):
        client.stats()


def test_admission_bound_and_idempotent_enqueue(config):
    config["max_pending"] = 1
    a = Message("a", "fixture", "alice", "0", "A message.", "one", {})
    b = Message("b", "fixture", "bob", "0", "Another message.", "two", {})
    assert enqueue(config, a)["status"] == "PENDING"
    assert enqueue(config, a)["status"] == "PENDING"
    assert enqueue(config, b)["status"] == "DEFERRED_ADMISSION"
    assert (
        enqueue(dict(config, max_message_chars=2), b)["status"]
        == "UNAVAILABLE_ADMISSION"
    )


def packet():
    texts = ["Míra repaired a pump.", "She meant the blue pump."]
    return dict(
        schema_version=1,
        id="authored-guide-fixture",
        source_group="authored-only",
        source="authored test, not independent gold",
        license="repository fixture",
        split="final",
        version=1,
        prefix=2,
        turns=[
            dict(id=str(i), speaker="user", text=t, text_hash=text_hash(t), index=i)
            for i, t in enumerate(texts)
        ],
        masks={k: False for k in SECTIONS},
        labels=blank_labels(),
        reviews=[],
        adjudication=None,
    )


def test_blinded_prefix_removes_future_and_preferences():
    row = packet()
    row["labels"]["occurrences"] = [
        dict(id="m", turn="1", start=0, end=3, text="She", kind="entity")
    ]
    view = blind_prefix(row, 1)
    assert len(view["turns"]) == view["prefix"] == 1 and not any(
        view["labels"].values()
    )
    assert not view["reviews"] and view["adjudication"] is None


@pytest.mark.parametrize(
    "fault", ["span", "unicode", "future", "dangling", "version", "provenance"]
)
def test_annotation_validator_rejects_contract_losses(fault):
    row = packet()
    row["labels"]["occurrences"] = [
        dict(id="m", turn="0", start=0, end=4, text="Míra", kind="entity")
    ]
    validate(row)
    if fault == "span":
        row["labels"]["occurrences"][0]["end"] = 99
    elif fault == "unicode":
        row["labels"]["occurrences"][0]["end"] = 5
    elif fault == "future":
        row["labels"]["occurrences"][0]["turn"] = "2"
    elif fault == "dangling":
        row["labels"]["identities"] = [
            dict(id="i", left="m", right="absent", relation="same", level="instance")
        ]
    elif fault == "version":
        row["version"] = 2
    else:
        row["reviews"] = [dict(reviewer_id="anonymous")]
    with pytest.raises(ValueError):
        validate(row)


def test_reviewed_final_requires_independent_double_review():
    row = packet()
    with pytest.raises(ValueError, match="reviewer"):
        validate(row, reviewed=True)


def test_split_group_overlap_rejected():
    a = packet()
    b = copy.deepcopy(a)
    b.update(id="another", split="train")
    with pytest.raises(ValueError, match="split overlap"):
        validate_collection([a, b])


def test_native_review_adapter_partial_masks_and_ambiguity(tmp_path):
    row = packet()
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        assert evaluate_native(space, row, reviewed=False)["status"] == "UNREVIEWED"
        row["masks"]["queries"] = True
        row["labels"]["queries"] = [
            dict(
                id="q",
                prefix=2,
                pattern=["Active", "nonexistent"],
                acceptable_answers=[[]],
                status="unsupported",
                evidence=[],
            )
        ]
        result = evaluate_native(space, row, reviewed=False)
        assert result["eligible"] == result["correct"] == 1
        row["labels"]["queries"][0]["status"] = "unresolved"
        assert evaluate_native(space, row, reviewed=False)["eligible"] == 0


def test_correction_authority_and_original_arrival_are_preserved(config):
    from perception.storage import SQLiteStore

    old = Message("old", "fixture", "alice", "0", "The pump failed.", "one", {})
    enqueue(config, old)
    store = SQLiteStore(config["database"])
    first = store.connection.execute(
        "SELECT value FROM metadata WHERE key='arrival:old'"
    ).fetchone()[0]
    enqueue(config, old)
    assert (
        store.connection.execute(
            "SELECT value FROM metadata WHERE key='arrival:old'"
        ).fetchone()[0]
        == first
    )
    forged = Message(
        "forged",
        "fixture",
        "bob",
        "1",
        "A correction.",
        "one",
        {"withdraws_message_id": "old"},
    )
    with pytest.raises(ValueError, match="authenticated"):
        enqueue(config, forged)
    assert not store.connection.execute(
        "SELECT 1 FROM metadata WHERE key='cancel:old'"
    ).fetchone()
    correction = Message(
        "new",
        "fixture",
        "alice",
        "1",
        "A correction.",
        "one",
        {"withdraws_message_id": "old"},
    )
    enqueue(config, correction)
    assert store.connection.execute(
        "SELECT 1 FROM metadata WHERE key='cancel:old'"
    ).fetchone()
    store.close()


def test_review_disagreement_cannot_preserve_invalid_spans():
    row = packet()
    bad = blank_labels()
    bad["occurrences"] = [dict(id="x", turn="0", start=0, end=999, kind="entity")]
    row["reviews"] = [
        dict(
            reviewer_id="r",
            timestamp="2026-12-14",
            method="human_blind_first_pass",
            independence_declaration="independent",
            saw_model_predictions=False,
            labels=bad,
        )
    ]
    with pytest.raises(ValueError, match="Impossible"):
        validate(row)


def test_native_graph_adapter_counts_projection_loss_and_rejects_future(tmp_path):
    from perception.annotation_review import evaluate_graph

    row = blind_prefix(packet(), 1)
    row["masks"]["occurrences"] = True
    item = dict(id="m", turn="0", start=0, end=4, kind="entity")
    row["labels"]["occurrences"] = [item]
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        space.apply(
            "fixture",
            [
                ["Message", "m0", "c", "s", "0", row["turns"][0]["text"], 0],
                ["Occurrence", "o", "m0", [[0, 4]], "Míra", ["ENTITY"]],
            ],
        )
        result = evaluate_graph(space, row, {"0": "m0"}, reviewed=False)
        assert (
            result["eligible"] == result["projection_losses"] == 1
            and result["correct"] == 0
        )
        item["native_expectation"] = dict(
            pattern=["Occurrence", "o", "m0", [[0, 4]], "Míra", ["ENTITY"]],
            template="o",
            acceptable_answers=[["o"]],
        )
        assert evaluate_graph(space, row, {"0": "m0"}, reviewed=False)["correct"] == 1
        space.apply("future", [["Message", "m1", "c", "s", "1", "Future evidence", 1]])
        with pytest.raises(ValueError, match="future"):
            evaluate_graph(space, row, {"0": "m0"}, reviewed=False)


def test_job_cancellation_keeps_valid_partial_support(config, tmp_path):
    from perception.integrated_profile import build_pipeline
    from perception.integrated_runtime import cancel_pending

    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        pipeline, profile = build_pipeline(space, config)
        publish_profile(space, profile)
        msg = Message(
            "partial", "fixture", "alice", "0", "Alice repaired the pump.", "c", {}
        )
        pipeline.register(
            msg, __import__("perception.scheduling", fromlist=["Budget"]).Budget(30, 0)
        )
        space.apply(
            "partial-support",
            [
                [
                    "Proposition",
                    "p",
                    "partial",
                    ["Relation", "predicate:repair", ["Arg", "event", "e"]],
                ],
                [
                    "Assertion",
                    "a",
                    "partial",
                    "p",
                    "alice",
                    "POSITIVE",
                    "ASSERTED",
                    "UNKNOWN",
                    "DIRECT",
                    "UNQUOTED",
                ],
                ["Support", "support", "a", "partial", "source", "OBSERVATION"],
                ["Active", "support"],
            ],
        )
        before = pipeline.current_claims("c")
        old = pipeline.version("partial")
        cancel_pending(pipeline, "partial", {"requested": 1})
        assert pipeline.current_claims("c") == before and not pipeline.work("partial")
        assert pipeline.version("partial") != old
        assert not space.query(["Active", old])


def test_explicit_profile_switch_invalidates_old_pending_guards(config, tmp_path):
    import threading
    from perception.atom_service import AtomServer
    from perception.integrated_profile import build_pipeline
    from perception.integrated_runtime import switch_profile
    from perception.scheduling import Budget
    from perception.storage import SQLiteStore

    profile_config = copy.deepcopy(config)
    altered(
        profile_config, tmp_path, lambda p: p.update(name="cycle14-maintenance-test")
    )
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        pipeline, old = build_pipeline(space, config)
        publish_profile(space, old)
        msg = Message(
            "pending", "fixture", "alice", "0", "Alice inspected the pump.", "c", {}
        )
        enqueue(config, msg)
        pipeline.register(msg, Budget(30, 0))
        previous_version = pipeline.version(msg.message_id)
        with AtomServer(config["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = switch_profile(config, profile_config)
                assert result["invalidated_pending"] == ["pending"]
                assert read_profile(space)["id"] != old["id"]
                assert not space.query(["Active", old["id"]]) and not space.query(
                    ["Active", previous_version]
                )
                store = SQLiteStore(config["database"])
                assert (
                    json.loads(
                        store.connection.execute(
                            "SELECT value FROM metadata WHERE key='arrival:pending'"
                        ).fetchone()[0]
                    )["profile_id"]
                    == result["profile_id"]
                )
                store.close()
            finally:
                server.shutdown()
                thread.join()
