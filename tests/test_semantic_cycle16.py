"""Native transport/correction risks, deliberately separate from extraction."""

import copy
import json

import pytest

from perception.answer_transport import AnswerConsumer, encoded, native_view, _scope
from perception.atomspace import AtomSpace
from perception.contracts import Message
from perception.integrated_profile import load_profile, publish_profile
from perception.integrated_runtime import requested_id
from experiments.semantic.cycle14_oracles import serialize
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle16_common import configuration


def represented(space, count=2, context="transport"):
    words = [f'participant{i}é😀\\"~0' for i in range(count)]
    text = "repair " + " ".join(words)
    msg = Message("transport-message", "fixture", "author", "0", text, context)
    labels = dict(
        events=[
            dict(
                trigger=[0, 6],
                arguments=[
                    dict(
                        head=[text.index(word), text.index(word) + len(word)],
                        role="ARG0",
                    )
                    for word in words
                ],
            )
        ]
    )
    serialize(space, msg, labels)
    return msg


def collect(space, options):
    consumer = AnswerConsumer()
    pages = []
    for _ in range(128):
        page = space.answer_page(options)
        text = encoded(page)
        pages.append(text)
        consumer.accept(text)
        if consumer.current:
            return consumer, pages
        options = dict(
            options,
            cursor=consumer.verification_cursor
            if consumer.done
            else consumer.next_cursor,
            verify=consumer.done,
        )
    raise AssertionError("Finite page budget exhausted")


def test_large_event_and_unicode_reconstruct_from_actual_pages(tmp_path):
    profile = load_profile(configuration(tmp_path))
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        represented(space, 80)
        options = dict(conversation_id="transport")
        with space.mutex:
            before = native_view(space, _scope(options))
        native_before = space.atoms()
        consumer, pages = collect(space, options)
        assert len(pages) > 3 and all(len(p) <= 5000 for p in pages)
        assert consumer.result() == before
        assert space.atoms() == native_before
        assert (
            len([r for r in before["records"].values() if r["kind"] == "binding"]) == 80
        )
        missing = AnswerConsumer()
        for page in pages[:-2]:
            missing.accept(page)
        with pytest.raises(ValueError):
            missing.result()
        with pytest.raises(ValueError):
            missing.accept(pages[0])


def test_semantic_cursors_ignore_telemetry_and_other_contexts_but_reject_changes(
    tmp_path,
):
    profile = load_profile(configuration(tmp_path))
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        represented(space, 30)
        options = dict(conversation_id="transport")
        first = space.answer_page(options)
        cursor = first["next_cursor"]
        assert cursor
        space.apply(
            "unrelated",
            [
                [
                    "Proposal",
                    "telemetry",
                    "OPERATION_COST",
                    "other",
                    "x",
                    "NOT_SUPPORT",
                ],
                ["Message", "other", "another", "source", "0", "irrelevant", 1],
            ],
        )
        assert space.answer_page(dict(options, cursor=cursor))["status"] == "PAGE"
        assert (
            space.answer_page(
                dict(options, cursor=cursor, predicates=["predicate:repair"])
            )["status"]
            == "STALE_CURSOR"
        )
        eid = space.atoms("Support")[0][1]
        space.apply("withdraw", [], [["Active", eid]])
        assert (
            space.answer_page(dict(options, cursor=cursor))["status"] == "STALE_CURSOR"
        )
        empty, pages = collect(space, options)
        assert empty.result()["manifest"]["answers"] == []
        historical = space.answer_page(dict(options, mode="history"))
        assert historical["status"] == "PAGE"
        fresh = space.answer_page(options)["verification_cursor"]
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        assert (
            space.answer_page(dict(options, cursor=fresh, verify=True))["status"]
            == "STALE_CURSOR"
        )


def test_consumer_rejects_mixed_snapshot_and_false_completion(tmp_path):
    profile = load_profile(configuration(tmp_path))
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        represented(space, 30)
        options = dict(conversation_id="transport")
        first = space.answer_page(options)
        wrong = copy.deepcopy(first)
        wrong["complete"] = True
        with pytest.raises(ValueError):
            AnswerConsumer().accept(encoded(wrong))
        consumer = AnswerConsumer()
        consumer.accept(encoded(first))
        second = space.answer_page(dict(options, cursor=first["next_cursor"]))
        second["snapshot"] = "different"
        with pytest.raises(ValueError):
            consumer.accept(encoded(second))


def test_new_profile_ingress_matches_native_identity_and_historical_profiles_remain_fixed(
    tmp_path,
):
    for name in [
        "reference",
        "learned",
        "reference-shared",
        "reference-binding",
        "reference-composition",
    ]:
        cfg = configuration(tmp_path, name)
        assert requested_id(cfg) == load_profile(cfg)["id"]
    from experiments.semantic.cycle14_runtime import configuration as old

    assert (
        load_profile(old(tmp_path))["id"]
        == "executed-profile-v14:c472d7f1783de6fbf1812d9bd1b43e59311197842f5d702dd5eb11b6bb189af1"
    )


def test_all_dictionary_literals_roundtrip_without_text_injection():
    from perception.answer_transport import pack_document, unpack_document

    value = {
        "~0": ["~0", "~1", "~~", "~bad", '"\\😀', "native:" + "a" * 64] * 8,
        "long repeated key": [{"long repeated key": "long repeated value"}] * 4,
    }
    assert unpack_document(pack_document(value)) == value
    with pytest.raises(ValueError):
        unpack_document(json.dumps({"encoding": "unknown"}))
