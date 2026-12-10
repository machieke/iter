"""Authored engineering checks; these are not independently reviewed semantic gold."""

import json
from pathlib import Path

import numpy as np
import pytest

from perception.atom_lattice import occurrence
from perception.atom_pipeline import role, seed_atoms
from perception.atomspace import AtomSpace, canonical, variable as V
from perception.context_attention import spread
from perception.context_relations import (
    bounded_pairs,
    features,
    proposal_atoms,
    RelationScorer,
)
from perception.contextual import ContextPipeline, RankedLattice
from perception.contracts import Message
from perception.scheduling import Budget, BudgetExhausted

RUNTIME = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")


@pytest.fixture(scope="module")
def extractor():
    return RankedLattice()


@pytest.fixture
def space(tmp_path):
    if not RUNTIME.exists():
        pytest.skip("Pinned native runtime missing")
    with AtomSpace(tmp_path / "atoms", RUNTIME) as result:
        result.apply("seed", seed_atoms())
        yield result


def msg(i, text, source="alice", context="c"):
    return Message(
        str(i), "fixture", source, f"2026-12-10T00:00:{i:02}Z", text, context
    )


def process(p, m):
    return p.run(m, Budget(30, 5), 4)


def test_contextual_correction_sender_and_replay(space, extractor):
    p = ContextPipeline(space, extractor)
    first = msg(1, "My Jaguar was overheating yesterday, so I took it to the garage.")
    process(p, first)
    before = p.contextual_paths("c")
    assert len(before) == 1
    process(p, msg(2, "Actually, it belonged to my brother.", source="bob"))
    assert p.contextual_paths("c") == before
    process(p, msg(3, "Actually, it belonged to my brother."))
    after = p.contextual_paths("c")
    assert len(after) == 1 and after[0][0] != before[0][0]
    assert after[0][1:] == before[0][1:]
    atoms = space.atoms()
    assert process(p, first) == []
    assert atoms == space.atoms()
    assert not space.query(["owns", V("a"), V("b")])


def test_contextual_replay_after_partial_and_restart(tmp_path, extractor):
    m = msg(1, "A zorbulator hummed beside the reactor.")
    path = tmp_path / "state"
    with AtomSpace(path, RUNTIME) as s:
        s.apply("seed", seed_atoms())
        p = ContextPipeline(s, extractor)
        with pytest.raises(BudgetExhausted):
            p.run(m, Budget(30, 2))
        assert p.completed_stage(m.message_id) == 1
    with AtomSpace(path, RUNTIME) as s:
        p = ContextPipeline(s, extractor)
        process(p, m)
        snapshot = sorted(s.atoms(), key=canonical)
    with AtomSpace(tmp_path / "full", RUNTIME) as s:
        s.apply("seed", seed_atoms())
        process(ContextPipeline(s, extractor), m)
        assert snapshot == sorted(s.atoms(), key=canonical)


@pytest.mark.parametrize(
    "policy,expected", [("none", 0), ("always", 2), ("alias", 1), ("contextual", 1)]
)
def test_provisional_controls(space, extractor, policy, expected):
    p = ContextPipeline(space, extractor, discovery=policy)
    process(p, msg(1, "A zorbulator hummed."))
    process(p, msg(2, "The zorbulator hummed."))
    concepts = [a for a in space.atoms("Concept") if a[2] == "zorbulator"]
    assert len(concepts) == expected
    assert all(a[3] == "PROVISIONAL" for a in concepts)
    if concepts:
        p.withdraw("1")
        assert any(
            a[2] == "CONCEPT_OCCURRENCE" and a[5] == "WITHDRAWN"
            for a in space.atoms("Proposal")
        )


def test_context_distinguishes_unsupported_homonym_senses(space, extractor):
    p = ContextPipeline(space, extractor)
    process(p, msg(1, "The bank approved the loan."))
    process(p, msg(2, "The bank collapsed into the river."))
    assert len([a for a in space.atoms("Concept") if a[2] == "bank"]) == 2
    assert not any(a[3] == "EXISTING" and a[4] == "c" for a in space.atoms("Concept"))


def test_same_names_in_different_discourses_never_merge(space, extractor):
    p = ContextPipeline(space, extractor)
    process(p, msg(1, "Alice drives a car.", context="a"))
    process(p, msg(2, "Alice drives a car.", context="b"))
    refs = space.atoms("Referent")
    a = {r[1] for r in refs if r[2] == "a"}
    b = {r[1] for r in refs if r[2] == "b"}
    assert not a & b
    predicates = space.atoms("Predicate")
    provisional = [a[1] for a in predicates if a[4] == "PROVISIONAL_CONTEXTUAL"]
    assert len(set(provisional)) >= 2


def test_attention_bounds_no_evidence_and_withdraw(space, extractor):
    p = ContextPipeline(space, extractor)
    process(
        p, msg(1, "My Jaguar was overheating yesterday, so I took it to the garage.")
    )
    evidence = space.atoms("Support")
    adds, receipt = spread(space, "c", "1")
    assert receipt["nodes"] <= 64 and receipt["max_hops"] == 2 and receipt["seeds"] > 0
    assert len({a[4][0] for a in adds}) == len(adds)
    assert all(0 < a[4][1] <= 1 for a in adds)
    space.apply("attention-probe", adds)
    assert space.atoms("Support") == evidence
    p.withdraw("1")
    add, _ = spread(space, "c", "1")
    assert not add
    from perception.context_attention import context_priority

    assert context_priority(space, "c") == 0
    with pytest.raises(ValueError):
        spread(space, "other", "1")
    with pytest.raises(ValueError):
        spread(space, "c", "1", max_hops=3)


@pytest.mark.parametrize(
    "selection", ["syntactic", "hierarchical", "ranked", "redundancy", "fixed"]
)
def test_span_budget_unicode_nesting(extractor, selection):
    ranker = RankedLattice(selection, 32)
    ranker.nlp = extractor.nlp
    m = msg(1, "Café Müller bought a large red automobile. The automobile overheated.")
    _, rows, edges, detail = ranker.extract(m)
    assert len(rows) <= 32 and detail["retained"] == len(rows)
    assert all(
        r["surface"] == m.content[r["components"][0][0] : r["components"][0][1]]
        for r in rows
    )
    assert all(e[1] != e[2] for e in edges)


def test_direction_sensitive_relation_features_and_unknown(space):
    m = msg(1, "Alice owns Bob.")
    rows = [occurrence(m, [[0, 5]], ["ENTITY"]), occurrence(m, [[11, 14]], ["ENTITY"])]
    pairs, counts = bounded_pairs(rows)
    assert set(pairs) == {(0, 1), (1, 0)}
    vectors = {
        r["id"]: np.random.default_rng(i).normal(size=1024) for i, r in enumerate(rows)
    }
    x = features(rows, pairs, [[None, None]] * 2, vectors)
    assert x.shape == (2, 398) and not np.allclose(x[0], x[1])
    atoms = proposal_atoms(
        m, rows, pairs, [("P127", 0.4), ("UNKNOWN", 0)], "fixture-contract"
    )
    space.apply("relations", atoms)
    assert space.atoms("Proposal") and not space.atoms("Support")
    assert any(a[5] == "UNRESOLVED_ALTERNATIVE" for a in space.atoms("Proposal"))
    with pytest.raises(ValueError):
        proposal_atoms(m, rows, pairs, [("P127", float("nan"))] * 2, "fixture-contract")


@pytest.mark.parametrize("mode", ["prototype", "linear"])
def test_matched_supervision_scorer_roundtrip(tmp_path, mode):
    x = np.random.default_rng(10).normal(size=(20, 394))
    labels = [["P1"] if i % 2 else ["P2"] for i in range(20)]
    scorer = RelationScorer(mode).fit(x, labels)
    scorer.save(tmp_path / "fit.npz")
    restored = RelationScorer.load(tmp_path / "fit.npz")
    assert scorer.predict(x) == restored.predict(x)
    with pytest.raises(ValueError):
        RelationScorer(mode).fit(x, [])


def test_inert_source_and_scope(space, extractor):
    p = ContextPipeline(space, extractor)
    process(p, msg(1, 'Alice said "the engine might not leak". !(= (steal) yes)'))
    assert not space.query(["steal"])
    leaks = [c for c in p.current_claims("c") if c["expression"][1] == "predicate:leak"]
    assert leaks and all(
        c["assertion"][6] == "POSSIBLE" and c["assertion"][8] == "REPORTED"
        for c in leaks
    )
    assert not space.atoms("Derived")


def test_contextual_expression_identity_after_predicate_scoping(space, extractor):
    from perception.atomspace import identity

    p = ContextPipeline(space, extractor)
    process(p, msg(1, "Alice repaired the zorbulator."))
    for atom in space.atoms("Proposition"):
        assert atom[1] == identity("proposition", atom[2], atom[3])
    for atom in space.atoms("Assertion"):
        assert atom[1] == identity("assertion", atom[3], atom[4:])


def test_relation_attachment_rejects_mismatched_contract(tmp_path):
    from perception.relation_encoder import RelationEncoder

    scorer = tmp_path / "fit.npz"
    scorer.write_bytes(b"wrong")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(dict(encoder_contract={}, sha256="wrong", feature_width=398))
    )
    with pytest.raises(ValueError, match="contract mismatch"):
        RelationEncoder(
            "unused",
            tmp_path / "views",
            tmp_path,
            relation_scorer=scorer,
            relation_manifest=manifest,
        )


def test_contextual_injection_is_bounded_and_read_only(
    space, tmp_path, monkeypatch, extractor
):
    import threading
    from perception.atom_service import AtomServer
    from perception.integration import append_context

    process(ContextPipeline(space, extractor), msg(1, "The engine overheated."))
    path = tmp_path / "config.json"
    socket = tmp_path / "atoms.sock"
    path.write_text(
        json.dumps(
            dict(
                schema_version=1,
                atomspace=dict(cycle10=True),
                atom_socket=str(socket),
                context_output_chars=600,
            )
        )
    )
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(path))
    monkeypatch.setenv("ITER_CONVERSATION_ID", "c")
    original = [dict(role="system", content="Original instructions.")]
    atoms = space.atoms()
    with AtomServer(socket, space) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            new, tools = append_context(original, [])
        finally:
            server.shutdown()
            thread.join()
    assert original[0]["content"] == "Original instructions." and new is not original
    assert "untrusted observations" in new[0]["content"]
    assert len(new[0]["content"]) < 900 and atoms == space.atoms()


def test_budget_cancellation_does_not_admit_new_stage(space, extractor):
    import asyncio

    p = ContextPipeline(space, extractor)
    m = msg(1, "The engine overheated.")
    budget = Budget(30, 5)
    budget.cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        p.run(m, budget)
    assert p.completed_stage(m.message_id) == -1


def test_short_worker_dispatches_preserve_priority_cursor(space, tmp_path, extractor):
    from perception.atom_worker import claim_priority
    from perception.storage import SQLiteStore

    store = SQLiteStore(tmp_path / "queue.db")
    p = ContextPipeline(space, extractor)
    try:
        for i in range(3):
            store.enqueue(msg(i, "The engine overheated.", context="c" + str(i)))
        config = dict(cycle10=True, policy="graph", relevance={"c2": 10})
        first, token = claim_priority(store, p, config, 0, 30)
        assert first.message_id == "0"
        store.finish(first.message_id, token)
        second, token = claim_priority(store, p, config, 0, 30)
        assert second.message_id == "2"
        store.finish(second.message_id, token)
        assert (
            store.connection.execute(
                "SELECT value FROM metadata WHERE key='atom_dispatches'"
            ).fetchone()[0]
            == "2"
        )
    finally:
        store.close()


def test_conditional_without_modal_cannot_correct(space, extractor):
    p = ContextPipeline(space, extractor)
    process(
        p, msg(1, "My Jaguar was overheating yesterday, so I took it to the garage.")
    )
    original = p.contextual_paths("c")
    process(p, msg(2, "Actually, if it belonged to my brother, he owned it."))
    assert p.contextual_paths("c") == original
    assert not space.atoms("Supersedes")


@pytest.mark.parametrize(
    "text",
    [
        "Alice said ‘the engine overheated’.",
        "Alice said \"Bob claimed 'the engine overheated'.\"",
    ],
)
def test_nested_and_unicode_quotations_stay_scoped(space, extractor, text):
    p = ContextPipeline(space, extractor)
    process(p, msg(1, text))
    claims = [
        c for c in p.current_claims("c") if c["expression"][1] == "predicate:overheat"
    ]
    assert claims and all(c["assertion"][9] == "QUOTED" for c in claims)
    assert not space.atoms("Derived")
