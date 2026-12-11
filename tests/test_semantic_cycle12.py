"""Native registration, operation versioning and bounded refinement fixtures."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from perception.atomspace import AtomSpace, canonical, variable as V
from perception.contracts import Message
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import RegistrationLattice, registered_occurrence
from perception.scheduling import Budget, BudgetExhausted

RUNTIME = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")


@pytest.fixture(scope="module")
def extractor():
    return RegistrationLattice()


@pytest.fixture
def space(tmp_path):
    with AtomSpace(tmp_path / "atoms", RUNTIME) as s:
        yield s


def msg(text="Alice repaired the engine. She inspected it.", i="1", context="c"):
    return Message(i, "fixture", "alice", "2026-12-11T00:00:00Z", text, context)


def test_registration_has_no_interpretation(space, extractor):
    p = LazyPipeline(space, extractor)
    result = p.register(msg(), Budget(30, 0))
    assert result["registered"] > 0
    assert space.atoms("Occurrence") and space.atoms("Evidence") and p.work("1")
    assert (
        not space.atoms("Referent")
        and not space.atoms("Assertion")
        and not space.atoms("View")
    )
    assert all(r["state"] == "REGISTERED" for r in p.state("1"))
    before = space.stats()
    p.register(msg(), Budget(30, 0))
    assert space.stats() == before


def test_occurrence_ids_include_scope_source_and_revision():
    a = registered_occurrence(msg("Jaguar", context="a"), [[0, 6]])
    b = registered_occurrence(msg("Jaguar", context="b"), [[0, 6]])
    c = registered_occurrence(msg("Jaguar!", context="a"), [[0, 6]])
    assert len({a["id"], b["id"], c["id"]}) == 3


def test_shared_offsets_retain_multiple_kinds(extractor):
    _, rows, _, receipt = extractor.extract(msg("Alice repaired the engine."))
    assert len({r["id"] for r in rows}) == len(rows)
    assert any("ARGUMENT_HEAD" in r["kinds"] and "NOUN" in r["kinds"] for r in rows)
    assert receipt["omitted"] >= 0


@pytest.mark.parametrize("cap", [64, 128, 256, 512, 1024])
def test_registration_caps(cap):
    p = RegistrationLattice(budget=cap)
    _, rows, _, detail = p.extract(msg("Alice repaired the engine. " * 30))
    assert len(rows) <= cap and detail["omitted"] == detail["proposed"] - len(rows)


def test_cancel_before_registration(space, extractor):
    p = LazyPipeline(space, extractor)
    b = Budget(30, 1)
    b.cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        p.register(msg(), b)
    assert not space.atoms("Message")


def test_stale_ticket_rejected_atomically(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg()
    p.register(m, Budget(30, 0))
    ticket = p.prepare_operation(m, p.work("1")[0], Budget(30, 1))
    old = p.version("1")
    new = p.invalidate("1", "later-evidence")
    before = sorted(map(canonical, space.atoms()))
    assert new != old
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        p.publish(ticket, Budget(30, 1))
    assert sorted(map(canonical, space.atoms())) == before


def test_cancel_between_compute_and_publish(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg()
    p.register(m, Budget(30, 0))
    b = Budget(30, 1)
    ticket = p.prepare_operation(m, p.work("1")[0], b)
    before = space.stats()
    b.cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        p.publish(ticket, b)
    assert space.stats() == before


def test_concurrent_exact_operation_replay(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg()
    p.register(m, Budget(30, 0))
    ticket = p.prepare_operation(m, p.work("1")[0], Budget(30, 1))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: p.publish(ticket, Budget(30, 1)), range(2)))
    assert sum(bool(r.get("replayed")) for r in results) == 1
    assert (
        len(
            space.query(
                ["Refinement", ticket["id"], V("o"), V("v"), V("op"), V("s"), V("p")]
            )
        )
        == 1
    )


def test_pending_work_restart(tmp_path, extractor):
    path = tmp_path / "native"
    m = msg()
    with AtomSpace(path, RUNTIME) as s:
        p = LazyPipeline(s, extractor)
        with pytest.raises(BudgetExhausted):
            p.run(m, Budget(60, 2))
        pending = p.work("1")
        atoms = sorted(map(canonical, s.atoms()))
    with AtomSpace(path, RUNTIME) as s:
        p = LazyPipeline(s, extractor)
        assert p.work("1") == pending and sorted(map(canonical, s.atoms())) == atoms
        p.run(m, Budget(120, 500))
        assert not p.work("1") and s.atoms("Event") and s.atoms("Assertion")
        before = s.stats()
        p.run(m, Budget(30, 0))
        assert s.stats() == before


@pytest.mark.parametrize(
    "text",
    [
        "The mechanic might repair the engine.",
        "The mechanic did not repair the engine.",
        "Did the mechanic repair the engine?",
    ],
)
def test_scoped_composition(space, extractor, text):
    p = LazyPipeline(space, extractor)
    p.run(msg(text), Budget(120, 500))
    assertions = space.atoms("Assertion")
    assert assertions
    assert all(a[5:7] != ["POSITIVE", "ASSERTED"] for a in assertions)
    assert not space.query(["repair", V("s"), V("o")])


def test_native_guard_rejects_without_durable_intent(space):
    sequence = space.sequence
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        space.apply("stale", [["Active", "new"]], require=[["Active", "missing"]])
    assert space.sequence == sequence and not space.atoms("Active")


def test_source_mutation_rejected(space, extractor):
    p = LazyPipeline(space, extractor)
    p.register(msg(), Budget(30, 0))
    with pytest.raises(ValueError, match="immutable"):
        p.register(msg("Changed source"), Budget(30, 0))


def test_new_context_invalidates_prepared_ticket(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg()
    p.register(m, Budget(30, 0))
    ticket = p.prepare_operation(m, p.work("1")[0], Budget(30, 1))
    p.register(msg("Later evidence arrived.", i="2"), Budget(30, 0))
    with pytest.raises(RuntimeError, match="stale_required_atom"):
        p.publish(ticket, Budget(30, 1))


def test_withdrawn_evidence_cannot_resurrect(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg("Alice repaired the engine.")
    p.run(m, Budget(60, 500))
    assert p.current_claims("c")
    p.withdraw("1")
    assert not p.current_claims("c")
    assert all(r["state"] == "INVALIDATED" for r in p.state("1"))
    p.invalidate("1", "resume-with-later-evidence")
    p.run(m, Budget(60, 500))
    assert not p.current_claims("c")


def test_targeted_revision_preserves_unrelated_claims(space, extractor):
    from perception.atom_pipeline import role

    p = LazyPipeline(space, extractor)
    p.run(msg("Alice repaired the engine. Bob inspected the car."), Budget(60, 500))
    claims = p.current_claims("c")
    target = next(c for c in claims if c["expression"][1] == "predicate:repair")
    unrelated = [c for c in claims if c["expression"][1] != "predicate:repair"]
    replacement = role(unrelated[0]["expression"], "agent")
    correction = msg("Actually Bob repaired it.", i="2")
    p.revise(correction, target["assertion"][1], roles={"agent": replacement})
    assert all(c in p.current_claims("c") for c in unrelated)
    assert p.revise(correction, target["assertion"][1], roles={"agent": replacement})[
        "replayed"
    ]
    assert not space.query(["Active", target["evidence"]])


def test_jaguar_alternatives_native(space, extractor):
    p = LazyPipeline(space, extractor)
    p.run(msg("A Jaguar rested."), Budget(60, 500))
    assert {a[3] for a in space.atoms("Hypothesis")} >= {
        "concept:animal",
        "concept:vehicle",
    }


def test_native_count_admission_is_atomic(space):
    space.apply("one", [["Active", "one"]])
    before = space.sequence
    with pytest.raises(RuntimeError, match="native_count_admission"):
        space.apply("two", [["Active", "two"]], max_counts={"Active": 1})
    assert space.sequence == before and space.atoms("Active") == [["Active", "one"]]


def test_reentered_completion_state(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg("Alice repaired the engine.")
    p.run(m, Budget(60, 500))
    p.invalidate("1", "new-evidence")
    p.run(m, Budget(60, 500))
    assert all(r["state"] == "REFINED" for r in p.state("1"))


def test_prepared_operation_is_deterministic(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg()
    p.register(m, Budget(30, 0))
    w = p.work("1")[0]
    a = p.prepare_operation(m, w, Budget(30, 1))
    b = p.prepare_operation(m, w, Budget(30, 1))
    assert a == b


def test_reserved_json_words_remain_source_strings(space, extractor):
    p = LazyPipeline(space, extractor)
    m = msg("Alice said true, false and null.")
    p.run(m, Budget(60, 500))
    rows = p.rows(m.message_id)
    assert {r["lexical"] for r in rows} >= {"true", "false", "null"}
    assert all(isinstance(r["surface"], str) for r in rows)
    space.apply(
        "literal-nested",
        [["Proposal", "literal", "TEST", "true", ["false", "null", 1], "DATA"]],
    )
    assert space.query(
        ["Proposal", "literal", "TEST", V("a"), V("b"), "DATA"], [V("a"), V("b")]
    ) == [["true", ["false", "null", 1]]]
