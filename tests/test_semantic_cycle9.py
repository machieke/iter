"""Authored engineering fixtures against actual pinned PeTTa, never semantic gold."""

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from perception.atom_lattice import LatticeExtractor, occurrence
from perception.atom_pipeline import AtomPipeline, role, seed_atoms
from perception.atom_service import AtomClient, AtomServer
from perception.atomspace import AtomSpace, canonical, variable as V
from perception.contracts import Message
from perception.scheduling import Budget, BudgetExhausted

RUNTIME = Path(os.getenv("ITER_PETTA_RUNTIME", "/tmp/iter-cycle5-petta-clean-akvg6w11"))


@pytest.fixture(scope="module")
def extractor():
    pytest.importorskip("spacy")
    value = LatticeExtractor()
    value.parse(message("warmup", "A car moves."))
    return value


@pytest.fixture
def space(tmp_path):
    if not RUNTIME.is_dir():
        pytest.skip(
            "Pinned actual PeTTa checkout unavailable; integration gate cannot pass"
        )
    with AtomSpace(tmp_path / "atoms", RUNTIME) as result:
        result.apply("seed", seed_atoms())
        yield result


def message(identifier, text, context="vehicle", source="author", timestamp=None):
    return Message(
        identifier,
        "fixture",
        source,
        timestamp or "2026-12-03T17:00:" + identifier.zfill(2) + "Z",
        text,
        context,
    )


def run(pipeline, msg):
    return pipeline.run(msg, Budget(60, 5))


def typed(pipeline, context, predicate):
    return [
        c
        for c in pipeline.current_claims(context)
        if c["expression"][1] == "predicate:" + predicate
    ]


def first():
    return message(
        "01", "My Jaguar was overheating yesterday, so I took it to the garage."
    )


def test_actual_scoped_graph_correction_and_two_link_pln(space, extractor):
    p = AtomPipeline(space, extractor)
    run(p, first())
    overheat, visit, owned = [
        typed(p, "vehicle", k)[0] for k in ("overheat", "visit", "owns")
    ]
    ref = role(overheat["expression"], "participant")
    assert (
        ref
        == role(visit["expression"], "participant")
        == role(owned["expression"], "possessed")
    )
    assert overheat["assertion"][7] == "yesterday"
    hypotheses = space.query(
        ["Hypothesis", V("id"), ref, V("concept"), V("score"), V("kind"), "01"],
        V("concept"),
    )
    assert set(hypotheses) == {"concept:vehicle", "concept:animal", "UNKNOWN"}
    answer = space.pln("vehicle", role(overheat["expression"], "event"))
    assert answer["premises"] == 1 and answer["confidence"] == pytest.approx(0.648)
    assert len(answer["stamps"]) == 3 and answer["trace"]
    assert space.pln("other", role(overheat["expression"], "event"))["premises"] == 0
    before = space.atoms("Event")
    path_before = p.contextual_paths("vehicle")
    assert len(path_before) == 1 and path_before[0][1] == ref
    run(p, message("02", "Actually, it belonged to my brother."))
    assert space.atoms("Event") == before
    assert typed(p, "vehicle", "visit") == [visit] and typed(
        p, "vehicle", "overheat"
    ) == [overheat]
    current = typed(p, "vehicle", "owns")
    assert len(current) == 1 and role(current[0]["expression"], "possessed") == ref
    assert role(current[0]["expression"], "owner") != role(owned["expression"], "owner")
    assert space.query(["Active", owned["evidence"]]) == []
    assert space.query(owned["assertion"]) == [owned["assertion"]]
    assert len(space.atoms("Supersedes")) == 1
    assert len(space.atoms("Derived")) == 1
    path_after = p.contextual_paths("vehicle")
    assert len(path_after) == 1 and path_after[0][1:] == path_before[0][1:]
    assert path_after[0][0] != path_before[0][0]


def test_homonyms_distinct_discourse_and_no_duplicate_referent_identity(
    space, extractor
):
    p = AtomPipeline(space, extractor)
    run(p, first())
    run(p, message("03", "The jaguar stalked its prey.", "animal"))
    car = role(typed(p, "vehicle", "overheat")[0]["expression"], "participant")
    cat = role(typed(p, "animal", "stalk")[0]["expression"], "agent")
    assert car != cat
    refs = space.atoms("Referent")
    assert len(refs) == len({a[1] for a in refs})
    assert not typed(p, "animal", "owns")


@pytest.mark.parametrize(
    "text,polarity,modal",
    [
        ("I don't think the engine is leaking.", "UNKNOWN", "BELIEF"),
        ("The engine is not leaking.", "NEGATIVE", "ASSERTED"),
        ("The engine might be leaking.", "POSITIVE", "POSSIBLE"),
        ("Is the engine leaking?", "POSITIVE", "QUESTION"),
    ],
)
def test_scope_and_no_unconditional_leaks(space, extractor, text, polarity, modal):
    p = AtomPipeline(space, extractor)
    run(p, message("04", text, "scope"))
    claims = typed(p, "scope", "leak")
    assert claims and all(c["assertion"][5:7] == [polarity, modal] for c in claims)
    assert space.query(["leak", V("x")]) == []
    assert space.query(["Relation", "predicate:leak", V("args")]) == []
    assert not space.atoms("Derived")


def test_reported_conflict_keeps_separate_speakers_and_content(space, extractor):
    p = AtomPipeline(space, extractor)
    run(
        p,
        message(
            "05", "Alice said the engine was leaking, but Bob disagreed.", "reported"
        ),
    )
    leak = typed(p, "reported", "leak")[0]
    disagreements = [
        c for c in typed(p, "reported", "disagree") if role(c["expression"], "content")
    ]
    assert len(disagreements) == 1
    disagreement = disagreements[0]
    assert leak["assertion"][8] == "REPORTED"
    assert disagreement["assertion"][8] == "DIRECT"
    assert role(disagreement["expression"], "speaker") != leak["assertion"][4]
    assert role(disagreement["expression"], "content") == leak["assertion"][3]


def test_unknown_concept_uncertainty_no_promotion(space, extractor):
    p = AtomPipeline(space, extractor)
    run(p, message("06", "A zorbulator hummed beside the reactor.", "novel"))
    concepts = space.atoms("Concept")
    novel = [a for a in concepts if a[2] == "zorbulator"]
    assert len(novel) == 1 and novel[0][3:] == ["PROVISIONAL", "novel"]
    assert any(a[2:4] == ["MISSING_INVENTORY", "YES"] for a in space.atoms("Indicator"))
    assert any(a[3] == "UNKNOWN" for a in space.atoms("Hypothesis"))
    assert all(a[5] == "UNCALIBRATED_SCORE" for a in space.atoms("Hypothesis"))


def test_lattice_unicode_overlap_and_explicit_discontinuous_components(extractor):
    m = message("07", "Zoë’s red Jaguar overheated near Café Élan.")
    _, rows, edges, _ = extractor.extract(m)
    assert edges and any(len(r["surface"].split()) > 1 for r in rows)
    assert all(
        r["surface"] == m.content[r["components"][0][0] : r["components"][0][1]]
        for r in rows
    )
    discontinuous = occurrence(m, [[0, 3], [10, 16]])
    assert discontinuous["surface"] == "Zoë … Jaguar"
    assert (
        discontinuous["id"]
        == occurrence(m, [[0, 3], [10, 16]], ["different-kind"])["id"]
    )


def test_repeat_resume_restart_rebuild_and_withdraw(tmp_path, extractor):
    directory = tmp_path / "retained"
    with AtomSpace(directory, RUNTIME) as s:
        s.apply("seed", seed_atoms())
        p = AtomPipeline(s, extractor)
        with pytest.raises(BudgetExhausted):
            p.run(first(), Budget(60, 2))
        assert p.completed_stage("01") == 1 and not s.atoms("Assertion")
        budget = Budget(60, 5)
        budget.cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            p.run(first(), budget)
        assert p.completed_stage("01") == 1
    with AtomSpace(directory, RUNTIME) as s:
        p = AtomPipeline(s, extractor)
        run(p, first())
        run(p, message("02", "Actually, it belonged to my brother."))
        snapshot = sorted(s.atoms(), key=canonical)
        assert run(p, first()) == []
        assert sorted(s.atoms(), key=canonical) == snapshot
        assert s.stats()["atoms"] == s.stats()["unique_atoms"]
    with AtomSpace(tmp_path / "fresh", RUNTIME) as s:
        s.apply("seed", seed_atoms())
        p = AtomPipeline(s, extractor)
        run(p, first())
        run(p, message("02", "Actually, it belonged to my brother."))
        assert sorted(s.atoms(), key=canonical) == snapshot
        p.withdraw("01")
        assert not typed(p, "vehicle", "overheat") and not typed(p, "vehicle", "visit")
        assert typed(p, "vehicle", "owns")
        assert not s.atoms("Derived")
        assert p.withdraw("01") == dict(replayed=True)


def test_native_transaction_rollback_durable_intent_and_concurrent_replay(tmp_path):
    directory = tmp_path / "recovery"
    atom = ["Concept", "c", "Untrusted !(= (foo) (halt))", "PROVISIONAL", "ctx"]
    with AtomSpace(directory, RUNTIME) as s:
        with pytest.raises(RuntimeError):
            s.apply("bad", [atom], fault="rollback")
        assert s.atoms("Concept") == []
        with pytest.raises(RuntimeError):
            s.apply("durable", [atom], fault="after-journal")
    with AtomSpace(directory, RUNTIME) as s:
        assert s.atoms("Concept") == [atom]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: s.apply("durable", [atom]), range(12)))
        assert all(r["replayed"] for r in results)
        assert s.stats()["atoms"] == s.stats()["unique_atoms"] == 2
        with pytest.raises(RuntimeError):
            AtomSpace(directory, RUNTIME)
        with pytest.raises(RuntimeError):
            s.apply(
                "conflicting-identity",
                [["Concept", "c", "Changed", "PROVISIONAL", "ctx"]],
            )
    with AtomSpace(directory, RUNTIME) as s:
        assert s.atoms("Concept") == [atom]


def test_unsafe_executable_text_is_data_and_schema_rejects_code(space, extractor):
    p = AtomPipeline(space, extractor)
    text = '!(remove-atom &self $x) (= (owned) (halt)) "The engine leaks."'
    run(p, message("09", text, "adversarial"))
    assert space.atoms("Message")[0][5] == text
    assert not space.query(["owned"])
    for atom in (
        ["=", ["foo"], ["halt"]],
        ["Concept", V("x"), "x", "PROVISIONAL", "ctx"],
    ):
        with pytest.raises(ValueError):
            space.apply("unsafe", [atom])
    with pytest.raises(ValueError):
        space.apply("delete-history", [], space.atoms("Message"))


def test_message_ids_immutable_and_socket_queries_share_actual_state(
    space, extractor, tmp_path
):
    path = tmp_path / "s.sock"
    with AtomServer(path, space) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = AtomClient(path)
            p = AtomPipeline(client, extractor)
            run(p, first())
            assert client.stats() == space.stats()
            assert client.atoms("Assertion") == space.atoms("Assertion")
            with pytest.raises(ValueError):
                run(p, message("01", "Changed content"))
            with pytest.raises(RuntimeError):
                client.request("eval", code="!(halt)")
        finally:
            server.shutdown()
            thread.join()


def test_ambiguous_pronoun_never_supersedes_ownership(space, extractor):
    p = AtomPipeline(space, extractor)
    run(p, first())
    space.apply(
        "ambiguous-focus",
        [["Focus", "vehicle", "another-ref", "01", first().timestamp]],
    )
    old = typed(p, "vehicle", "owns")[0]
    run(p, message("02", "Actually, it belonged to my brother."))
    assert space.query(["Active", old["evidence"]])
    assert not space.atoms("Supersedes")


def test_conflicting_speakers_and_out_of_order_do_not_erase_newer_claim(
    space, extractor
):
    p = AtomPipeline(space, extractor)
    run(p, first())
    run(p, message("03", "Actually, it belonged to my brother.", source="bob"))
    assert len(typed(p, "vehicle", "owns")) == 2
    run(
        p,
        message(
            "04",
            "Actually, it belonged to my sister.",
            timestamp="2026-12-03T17:00:02Z",
        ),
    )
    # Separate author ownership may revise only that author's earlier assertion.
    assert len(typed(p, "vehicle", "owns")) == 2
    assert typed(p, "vehicle", "overheat") and typed(p, "vehicle", "visit")


def test_conditional_correction_does_not_withdraw_asserted_ownership(space, extractor):
    p = AtomPipeline(space, extractor)
    run(p, first())
    old = typed(p, "vehicle", "owns")[0]
    run(p, message("02", "Actually, it might belong to my brother."))
    assert space.query(["Active", old["evidence"]])
    assert not space.atoms("Supersedes")


def test_priority_worker_fairness_and_conversation_order(space, extractor, tmp_path):
    from perception.atom_worker import claim_priority, defer
    from perception.storage import SQLiteStore

    store = SQLiteStore(tmp_path / "queue.db")
    try:
        for msg in (
            message("01", "A car waits.", "low"),
            message("02", "It moves.", "low"),
            message("03", "Actually, a car overheated.", "urgent"),
        ):
            store.enqueue(msg)
        pipeline = AtomPipeline(space, extractor)
        config = dict(policy="priority", relevance=dict(urgent=10, low=0.1))
        selected, token = claim_priority(store, pipeline, config, 1, 60)
        assert selected.conversation_id == "urgent"
        store.finish(selected.message_id, token)
        selected, token = claim_priority(store, pipeline, config, 4, 60)
        assert selected.message_id == "01"
        # A future lease blocks later messages in the same conversation after a restart.
        assert claim_priority(store, pipeline, config, 5, 60) is None
        defer(store, selected.message_id, token)
        selected, token = claim_priority(store, pipeline, config, 8, 60)
        assert selected.message_id == "01"
        store.finish(selected.message_id, token)
        assert claim_priority(store, pipeline, config, 9, 60)[0].message_id == "02"
    finally:
        store.close()


def test_query_bounds_fail_explicitly_and_journal_corruption_fails_closed(tmp_path):
    directory = tmp_path / "bounded"
    with AtomSpace(directory, RUNTIME) as space:
        space.apply("seed", seed_atoms())
        with pytest.raises(RuntimeError, match="query_bound_exceeded"):
            space.query(V("any"), limit=1)
    path = directory / "journal.jsonl"
    record = json.loads(path.read_text())
    record["request"]["id"] = "tampered"
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="Corrupt"):
        AtomSpace(directory, RUNTIME)


def test_embedding_boundary_control_uses_input_offsets_and_fixed_cosine_jumps():
    from perception.atom_lattice import embedding_boundaries

    m = message("08", "red car. green tree")
    words = LatticeExtractor().cheap(m)
    rows = embedding_boundaries(
        m, words, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    )
    assert [r["surface"] for r in rows] == ["red car", "green tree"]


def test_passive_roles_and_missing_arguments_remain_explicit(space, extractor):
    p = AtomPipeline(space, extractor)
    run(p, message("20", "The car was owned by Alice.", "passive"))
    claim = typed(p, "passive", "owns")[0]
    refs = {a[1]: a[3] for a in space.atoms("Referent")}
    occurrences = {a[1]: a[4] for a in space.atoms("Occurrence")}
    assert occurrences[refs[role(claim["expression"], "owner")]] == "Alice"
    assert occurrences[refs[role(claim["expression"], "possessed")]] == "car"
    run(p, message("21", "The car was repaired.", "passive"))
    repair = typed(p, "passive", "repair")[0]["expression"]
    assert role(repair, "agent") == "UNKNOWN"
    assert occurrences.get(refs.get(role(repair, "patient"))) is None
    assert role(repair, "patient") != "UNKNOWN"
