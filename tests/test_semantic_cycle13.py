"""Native selection/frontier mechanics and bounded nonneutral optimization."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pytest
from perception.atomspace import AtomSpace, canonical
from perception.contracts import Message
from perception.joint_grounding import JointPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget, BudgetExhausted
from perception.semantic_selection import compatibility, optimize, objective

RUNTIME = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")


@pytest.fixture(scope="module")
def extractor():
    return RegistrationLattice("high-recall", 512)


def message():
    return Message(
        "c13",
        "fixture",
        "alice",
        "2026-12-12",
        "Alice repaired the engine. She inspected it. I own the car.",
        "test13",
    )


@pytest.fixture
def pipeline(tmp_path, extractor):
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        yield JointPipeline(space, extractor, selector="joint", selected_budget=32)


def selection_ticket(p):
    m = message()
    p.register(m, Budget(60, 0))
    return p.prepare_operation(
        m, p.select_work(m, p.work(m.message_id), 0), Budget(60, 1)
    )


def test_registration_selection_no_support(pipeline):
    p = pipeline
    ticket = selection_ticket(p)
    before = p.space.atoms("Occurrence")
    p.publish(ticket, Budget(60, 1))
    assert p.space.atoms("Occurrence") == before
    assert not p.space.atoms("Support") and not p.space.atoms("Assertion")
    assert len(p.selection("c13")[1]) == len(before)
    assert sum(r[1] == "SELECTED" for r in p.selection("c13")[1]) <= 32
    assert all(r["selected"] in {"SELECTED", "DEFERRED"} for r in p.state("c13", 512))


def test_selection_cancel_and_stale(pipeline):
    p = pipeline
    ticket = selection_ticket(p)
    b = Budget(30, 1)
    b.cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        p.publish(ticket, b)
    assert p.selection("c13")[0] is None
    p.invalidate("c13", "correction")
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        p.publish(ticket, Budget(30, 1))
    assert p.selection("c13")[0] is None


def test_selection_concurrent_replay(pipeline):
    p = pipeline
    ticket = selection_ticket(p)
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda _: p.publish(ticket, Budget(60, 1)), range(2)))
    assert sum(bool(r.get("replayed")) for r in receipts) == 1
    assert len(p.selection("c13")[1]) == len(p.rows("c13"))


def test_frontier_restart_and_cap(tmp_path, extractor):
    path = tmp_path / "restart"
    with AtomSpace(path, RUNTIME) as space:
        p = JointPipeline(space, extractor, selector="none", neighborhood_budget=64)
        with pytest.raises(BudgetExhausted):
            p.run(message(), Budget(120, 10))
        pending = p.work("c13")
        atoms = sorted(map(canonical, space.atoms()))
    with AtomSpace(path, RUNTIME) as space:
        p = JointPipeline(space, extractor, selector="none", neighborhood_budget=64)
        assert (
            p.work("c13") == pending and sorted(map(canonical, space.atoms())) == atoms
        )
        p.run(message(), Budget(120, 2000))
        pairs = [
            a[4][1:3] for a in space.atoms("Proposal") if a[2] == "DOCUMENT_RELATION"
        ]
        assert len(pairs) <= 64 and len({tuple(x) for x in pairs}) == len(pairs)
        assert not p.work("c13") and space.atoms("Assertion")
        before = space.stats()
        p.run(message(), Budget(30, 0))
        assert space.stats() == before


def test_withdraw_selection_does_not_restore_support(pipeline):
    p = pipeline
    p.run(message(), Budget(120, 2000))
    assert p.current_claims("test13")
    p.withdraw("c13")
    assert not p.current_claims("test13") and p.selection("c13")[0] is None
    p.invalidate("c13", "later")
    p.run(message(), Budget(120, 2000))
    assert not p.current_claims("test13")


def test_typed_nesting_is_not_flat_overlap():
    a = dict(components=[[0, 20]], kinds=["EVENT"], head=1)
    b = dict(components=[[5, 10]], kinds=["NOUN"], head=2)
    assert compatibility(a, b)[1] > 0
    assert compatibility(dict(a, kinds=["NOUN_PHRASE"]), b)[1] < 0


@pytest.mark.parametrize("method", ["independent", "greedy", "beam", "joint"])
def test_small_exact_nonzero_graph(method):
    unary = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    matrix = np.zeros((6, 6))
    matrix[0, 1] = matrix[1, 0] = -2
    matrix[3, 4] = matrix[4, 3] = 2
    exact, _ = optimize(unary, matrix, 3, "exact")
    chosen, receipt = optimize(unary, matrix, 3, method)
    assert len(set(chosen)) == 3
    assert objective(exact, unary, matrix) >= receipt["objective"] - 1e-12
    if method in {"joint", "beam"}:
        independent, _ = optimize(unary, matrix, 3, "independent")
        assert receipt["objective"] >= objective(independent, unary, matrix)


def test_task_reactivation_preserves_ids_and_support_budget(tmp_path, extractor):
    m = Message(
        "reactivate",
        "fixture",
        "alice",
        "2026",
        " ".join(f"Alice repaired engine number {i}." for i in range(12)),
        "reactivate",
    )
    with AtomSpace(tmp_path / "reactivate", RUNTIME) as s:
        p = JointPipeline(s, extractor, selected_budget=32, neighborhood_budget=64)
        p.run(m, Budget(120, 4000))
        ids = {r["id"] for r in p.rows(m.message_id)}
        rejected = next(
            r["occurrence"]
            for r in p.state(m.message_id, 512)
            if r["selected"] == "DEFERRED"
        )
        before = len(s.atoms("Support"))
        p.reactivate(m, rejected)
        p.run(m, Budget(120, 4000))
        assert ids == {r["id"] for r in p.rows(m.message_id)}
        assert (
            sum(r["selected"] == "SELECTED" for r in p.state(m.message_id, 512)) == 32
        )
        assert not p.work(m.message_id)
        assert p.reactivate(m, rejected)["replayed"]
        # A newly activated clause can add source claims, but attention has no Support.
        assert all(a[5] != "REFINEMENT_REQUEST" for a in s.atoms("Support"))
        assert len(s.atoms("Support")) >= before


def test_distinct_frontier_tickets_share_atomic_budget(pipeline):
    p = pipeline
    m = message()
    p.register(m, Budget(60, 0))
    for turn in range(500):
        work = p.work(m.message_id)
        chosen = p.select_work(m, work, turn)
        if chosen[3] == "relations":
            break
        p.publish(p.prepare_operation(m, chosen, Budget(60, 1)), Budget(60, 1))
    relations = [w for w in p.work(m.message_id) if w[3] == "relations"]
    tickets = []
    for w in relations:
        t = p.prepare_operation(m, w, Budget(60, 1))
        if any(a[0] == "Proposal" and a[2] == "DOCUMENT_RELATION" for a in t["add"]):
            tickets.append(t)
        if len(tickets) == 2:
            break
    assert len(tickets) == 2
    p.publish(tickets[0], Budget(60, 1))
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        p.publish(tickets[1], Budget(60, 1))
    assert (
        len([a for a in p.space.atoms("Proposal") if a[2] == "DOCUMENT_RELATION"]) == 1
    )


def test_reselection_invalidates_interpretation_ticket(pipeline):
    p = pipeline
    m = message()
    p.publish(selection_ticket(p), Budget(60, 1))
    work = p.select_work(m, p.work(m.message_id), 1)
    t = p.prepare_operation(m, work, Budget(60, 1))
    p.reactivate(m, work[1])
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        p.publish(t, Budget(60, 1))


@pytest.mark.parametrize("policy", ["lazy", "global", "ranked"])
def test_native_frontier_matches_bounded_candidate_set(tmp_path, extractor, policy):
    from perception.semantic_neighborhoods import candidates

    m = message()
    with AtomSpace(tmp_path / policy, RUNTIME) as s:
        p = JointPipeline(
            s,
            extractor,
            selector="none",
            relation_policy=policy,
            neighborhood_budget=64,
        )
        p.register(m, Budget(60, 0))
        w = p.select_work(m, p.work(m.message_id), 0)
        p.publish(p.prepare_operation(m, w, Budget(60, 1)), Budget(60, 1))
        _, choices = p.selection(m.message_id)
        expected, _ = candidates(
            extractor.parse(m),
            p.rows(m.message_id),
            [c[0] for c in choices if c[1] == "SELECTED"],
            unary={c[0]: c[2] for c in choices},
            policy=policy,
            limit=64,
        )
        p.run(m, Budget(120, 2000))
        actual = {
            (a[4][1], a[4][2])
            for a in s.atoms("Proposal")
            if a[2] == "DOCUMENT_RELATION"
        }
        assert actual == {(a, b) for a, b, _ in expected}


def test_selection_only_stream_bounds_cache_without_changing_scores(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import perception.joint_grounding as joint

    monkeypatch.setattr(joint, "VECTOR_LIMIT", 64)

    class Encoder:
        contracts = {"mean-prefix": SimpleNamespace(identity="authored-cache-fixture")}

        def encode(self, text, rows, budget=None):
            return {
                "mean-prefix": np.asarray(
                    [
                        np.full(1024, (i + 1) / 1000, dtype=np.float32)
                        for i in range(len(rows))
                    ]
                )
            }, {"forward_calls": 0, "mock": True}

        def attach(self, message, rows, budget):
            return [], {"forward_calls": 0, "mock": True}

    ranker = SimpleNamespace(
        contextual=True,
        contract="authored-cache-ranker",
        predict=lambda x: x[:, -16:].sum(1),
    )
    ex = RegistrationLattice("high-recall", 64)
    with AtomSpace(tmp_path / "stream", RUNTIME) as space:
        p = JointPipeline(
            space, ex, encoder=Encoder(), selector="independent", selected_budget=32
        )
        p.ranker = ranker
        for i in range(3):
            m = Message(
                f"cache-{i}",
                "fixture",
                "author",
                "2026",
                " ".join(f"Entity{i}_{j}" for j in range(72)) + " arrived.",
                f"cache-context-{i}",
            )
            with pytest.raises(BudgetExhausted):
                p.run(m, Budget(120, 1))
            rows = p.rows(m.message_id)
            assert len(p.vectors) <= 64
            assert {r["id"] for r in rows} <= set(p.vectors)
            with AtomSpace(tmp_path / f"isolated-{i}", RUNTIME) as isolated:
                fresh = JointPipeline(
                    isolated,
                    ex,
                    encoder=Encoder(),
                    selector="independent",
                    selected_budget=32,
                )
                fresh.ranker = ranker
                with pytest.raises(BudgetExhausted):
                    fresh.run(m, Budget(120, 1))
                assert p.selection(m.message_id)[1] == fresh.selection(m.message_id)[1]
            assert not space.atoms("Support")
