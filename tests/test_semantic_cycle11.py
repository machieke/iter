"""Authored compositional contracts; no independent contextual annotation claim."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from perception.atom_pipeline import role, seed_atoms
from perception.atomspace import AtomSpace, canonical, variable as V
from perception.composition import (
    CompositionalPipeline,
    RoleLattice,
    native_frames,
    normalized_graph,
)
from perception.contextual import ContextPipeline
from perception.contracts import Message
from perception.scheduling import Budget, BudgetExhausted

RUNTIME = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")


@pytest.fixture(scope="module")
def extractor():
    return RoleLattice()


@pytest.fixture
def space(tmp_path):
    with AtomSpace(tmp_path / "atoms", RUNTIME) as s:
        s.apply("seed", seed_atoms())
        yield s


def msg(i, text, source="alice", context="c"):
    return Message(
        str(i), "fixture", source, f"2026-12-11T00:00:{i:02}Z", text, context
    )


def process(p, m):
    return p.run(m, Budget(30, 5), 4)


def render(s, p, m):
    process(p, m)
    return normalized_graph(s, m.conversation_id)


def test_native_active_passive_and_role_reversal(tmp_path, extractor):
    texts = [
        "The mechanic repaired the Jaguar's cooling system.",
        "The Jaguar's cooling system was repaired by the mechanic.",
        "The Jaguar's cooling system repaired the mechanic.",
    ]
    outputs = []
    for i, text in enumerate(texts):
        with AtomSpace(tmp_path / str(i), RUNTIME) as s:
            s.apply("seed", seed_atoms())
            p = CompositionalPipeline(s, extractor)
            outputs.append(render(s, p, msg(1, text)))
            assert s.atoms("Event") and s.atoms("Assertion") and native_frames(s, "c")
            assert not s.query(["repair", V("a"), V("b")])
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2]


@pytest.mark.parametrize(
    "text,modality,polarity",
    [
        ("The mechanic might repair it.", "POSSIBLE", "POSITIVE"),
        ("The mechanic did not repair it.", "ASSERTED", "NEGATIVE"),
        ("Did the mechanic repair it?", "QUESTION", "POSITIVE"),
        ("If the mechanic repairs it, we can leave.", "POSSIBLE", "POSITIVE"),
    ],
)
def test_scope_does_not_assert_positive_repair(
    space, extractor, text, modality, polarity
):
    process(CompositionalPipeline(space, extractor), msg(1, text))
    repairs = [r for r in native_frames(space, "c") if r["frame"][2] == "repair"]
    assert repairs and all(r["assertion"][5:7] == [polarity, modality] for r in repairs)
    assert not any(r["assertion"][5:7] == ["POSITIVE", "ASSERTED"] for r in repairs)


@pytest.mark.parametrize(
    "text,kind",
    [
        ("The inspection of the engine by the mechanic ended.", "inspect"),
        ("The engine is hot.", "state"),
        ("The mechanic picked up the tool.", "pick_up"),
        ("The mechanic repaired and inspected the engine.", "inspect"),
        ("Alice said that the engine leaked.", "leak"),
    ],
)
def test_event_forms_and_unknown_arguments(space, extractor, text, kind):
    process(CompositionalPipeline(space, extractor), msg(1, text))
    assert any(r["frame"][2] == kind for r in native_frames(space, "c"))
    assert all(
        r["assertion"][8] in {"DIRECT", "REPORTED", "UNKNOWN"}
        for r in native_frames(space, "c")
    )


def test_reporting_and_denial_keep_separate_scope(space, extractor):
    p = CompositionalPipeline(space, extractor)
    process(
        p, msg(1, "Alice said the engine leaked. Bob denies that the engine leaked.")
    )
    leaks = [r for r in native_frames(space, "c") if r["frame"][2] == "leak"]
    assert len(leaks) == 2
    assert {r["assertion"][5] for r in leaks} == {"POSITIVE", "NEGATIVE"}
    assert all(r["assertion"][8] == "REPORTED" for r in leaks)
    assert len({r["assertion"][4] for r in leaks}) == 2


def test_ownership_revision_native_path_and_sender_isolation(space, extractor):
    p = CompositionalPipeline(space, extractor)
    original = msg(
        1, "My Jaguar was overheating yesterday, so I took it to the garage."
    )
    process(p, original)
    before = p.contextual_paths("c")
    assert len(before) == 1
    process(p, msg(2, "Actually, it belonged to my brother.", source="bob"))
    assert p.contextual_paths("c") == before
    process(p, msg(3, "Actually, it belonged to my brother."))
    after = p.contextual_paths("c")
    assert len(after) == 1 and after[0][0] != before[0][0]
    assert after[0][1:] == before[0][1:]
    assert process(p, original) == []


def test_same_names_and_events_do_not_union(space, extractor):
    p = CompositionalPipeline(space, extractor)
    process(p, msg(1, "Alice repaired a car. Another Alice repaired a truck."))
    repairs = [r for r in native_frames(space, "c") if r["frame"][2] == "repair"]
    assert len(repairs) == 2 and len({r["frame"][0] for r in repairs}) == 2
    assert len({role(r["expression"], "agent") for r in repairs}) == 2
    process(p, msg(2, "Alice repaired a car.", context="other"))
    assert not {r["frame"][0] for r in native_frames(space, "c")} & {
        r["frame"][0] for r in native_frames(space, "other")
    }


@pytest.mark.parametrize(
    "policy,expected", [("none", 0), ("always", 2), ("alias", 1), ("contextual", 1)]
)
def test_unknown_predicate_controls(space, extractor, policy, expected):
    p = CompositionalPipeline(space, extractor, discovery=policy)
    process(p, msg(1, "The mechanic calibrated the engine."))
    process(p, msg(2, "The mechanic calibrated the engine."))
    unknown = [
        a
        for a in space.atoms("Predicate")
        if a[4] == "PROVISIONAL_CONTEXTUAL" and a[1] != "predicate:UNKNOWN"
    ]
    assert len(unknown) == expected
    assert all(a[1].startswith("predicate:scoped-event-type:") for a in unknown)


@pytest.mark.parametrize("budget", [32, 64, 96])
def test_heads_share_budget_and_exact_unicode(space, extractor, budget):
    ex = RoleLattice("role", budget)
    ex.nlp = extractor.nlp
    m = msg(1, "Café Müller repaired the Jaguar's cooling system. " * 15)
    doc, rows, _, detail = ex.extract(m)
    assert len(rows) <= budget and detail["argument_heads_charged"]
    assert all(
        r["surface"] == " … ".join(m.content[a:b] for a, b in r["components"])
        for r in rows
    )
    adds, _, _, _ = CompositionalPipeline(space, ex)._identities(m, doc, rows)
    assert not [a for a in adds if a[0] == "Occurrence"]
    selected = {r["id"] for r in rows}
    assert all(a[1] in selected for a in adds if a[0] == "Reference")


def test_partial_restart_exact_rebuild_and_concurrent_replay(tmp_path, extractor):
    path = tmp_path / "state"
    m = msg(1, "The mechanic repaired the engine.")
    with AtomSpace(path, RUNTIME) as s:
        s.apply("seed", seed_atoms())
        p = CompositionalPipeline(s, extractor)
        with pytest.raises(BudgetExhausted):
            p.run(m, Budget(30, 2))
        assert p.completed_stage("1") == 1
    with AtomSpace(path, RUNTIME) as s:
        p = CompositionalPipeline(s, extractor)
        process(p, m)
        before = sorted(s.atoms(), key=canonical)
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(x == [] for x in pool.map(lambda _: process(p, m), range(8)))
        assert sorted(s.atoms(), key=canonical) == before
    with AtomSpace(tmp_path / "rebuilt", RUNTIME) as s:
        s.apply("seed", seed_atoms())
        process(CompositionalPipeline(s, extractor), m)
        assert sorted(s.atoms(), key=canonical) == before


def test_cancellation_and_inert_source(space, extractor):
    p = CompositionalPipeline(space, extractor)
    budget = Budget(30, 5)
    budget.cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        p.run(msg(1, "The mechanic repaired it."), budget)
    assert not space.atoms("Message")
    process(p, msg(2, "Alice said “the engine might not leak”. !(= (steal) yes)"))
    assert not space.query(["steal"])
    leaks = [r for r in native_frames(space, "c") if r["frame"][2] == "leak"]
    assert leaks and all(
        r["assertion"][6] == "POSSIBLE" and r["assertion"][9] == "QUOTED" for r in leaks
    )


def test_old_message_requires_explicit_migration(space, extractor):
    m = msg(1, "The engine leaked.")
    process(ContextPipeline(space), m)
    with pytest.raises(ValueError, match="incompatible"):
        process(CompositionalPipeline(space, extractor), m)


def test_native_withdrawal_preserves_history(space, extractor):
    p = CompositionalPipeline(space, extractor)
    process(p, msg(1, "The engine overheated."))
    assert space.atoms("Derived")
    history = space.atoms("Assertion")
    p.withdraw("1")
    assert not native_frames(space, "c") and not space.atoms("Derived")
    assert space.atoms("Assertion") == history


@pytest.mark.parametrize(
    "scope",
    [
        {"polarity": "NEGATIVE"},
        {"temporal": "tomorrow"},
        {"attribution": "REPORTED"},
        {"modality": "POSSIBLE"},
    ],
)
def test_targeted_scope_revision_preserves_unrelated_events(space, extractor, scope):
    p = CompositionalPipeline(space, extractor)
    process(p, msg(1, "The engine overheated. The mechanic repaired a car."))
    claims = native_frames(space, "c")
    target = next(r for r in claims if r["frame"][2] == "overheat")
    unrelated = [r for r in claims if r["frame"][2] == "repair"]
    p.revise(
        msg(2, "Correction to the earlier engine report."),
        target["assertion"][1],
        scope=scope,
    )
    after = native_frames(space, "c")
    assert [r for r in after if r["frame"][2] == "repair"] == unrelated
    updated = next(r for r in after if r["frame"][2] == "overheat")
    for k, index in [
        ("polarity", 5),
        ("modality", 6),
        ("temporal", 7),
        ("attribution", 8),
    ]:
        if k in scope:
            assert updated["assertion"][index] == scope[k]
    assert target["assertion"] in space.atoms("Assertion") and not space.atoms(
        "Derived"
    )


@pytest.mark.parametrize("name", ["agent", "patient"])
def test_targeted_argument_revision_and_source_check(space, extractor, name):
    p = CompositionalPipeline(space, extractor)
    process(
        p, msg(1, "The mechanic repaired the engine. A technician inspected a car.")
    )
    frames = native_frames(space, "c")
    target = next(r for r in frames if r["frame"][2] == "repair")
    other = next(r for r in frames if r["frame"][2] == "inspect")
    replacement = role(other["expression"], name)
    with pytest.raises(ValueError, match="source/context"):
        p.revise(
            msg(2, "Correction.", source="bob"),
            target["assertion"][1],
            roles={name: replacement},
        )
    p.revise(
        msg(3, "Correction to the earlier repair."),
        target["assertion"][1],
        roles={name: replacement},
    )
    updated = next(r for r in native_frames(space, "c") if r["frame"][2] == "repair")
    assert role(updated["expression"], name) == replacement
    assert updated["frame"][0] == target["frame"][0]


def test_delayed_disambiguation_keeps_alternatives(space, extractor):
    p = CompositionalPipeline(space, extractor)
    process(p, msg(1, "A Jaguar rested."))
    process(p, msg(2, "It stalked its prey in the forest."))
    hypotheses = [
        a
        for a in space.atoms("Hypothesis")
        if a[6] == "2" and a[3] in {"concept:vehicle", "concept:animal"}
    ]
    assert {a[3] for a in hypotheses} == {"concept:vehicle", "concept:animal"}
    assert max(a[4] for a in hypotheses if a[3] == "concept:animal") > max(
        a[4] for a in hypotheses if a[3] == "concept:vehicle"
    )
    assert not any(a[3] == "EXISTING" and a[4] == "c" for a in space.atoms("Concept"))


def test_revision_replay_payload_and_nary_attention(space, extractor):
    from perception.context_attention import argument_nodes, context_priority

    p = CompositionalPipeline(space, extractor)
    process(p, msg(1, "Alice and Bob repaired the engine."))
    frames = native_frames(space, "c")
    repair = next(r for r in frames if r["frame"][2] == "repair")
    assert argument_nodes(repair["expression"])
    assert context_priority(space, "c") >= 0
    correction = msg(2, "Correction to the repair time.")
    p.revise(correction, repair["assertion"][1], scope={"temporal": "tomorrow"})
    before = sorted(space.atoms(), key=canonical)
    assert p.revise(correction, repair["assertion"][1], scope={"temporal": "tomorrow"})[
        "replayed"
    ]
    assert sorted(space.atoms(), key=canonical) == before
    with pytest.raises(ValueError):
        p.revise(correction, repair["assertion"][1], scope={"temporal": "yesterday"})


def test_ordered_trigger_features_and_structural_abstention(extractor):
    import numpy as np
    from perception.atom_lattice import occurrence
    from perception.context_relations import relation_rows
    from perception.event_relations import event_features, pair_evidence, WIDTHS

    m = msg(1, "The mechanic repaired the engine. A star shone.")
    doc = extractor.parse(m)
    rows = []
    for word in ["mechanic", "engine", "star"]:
        token = next(t for t in doc if t.text == word)
        rows.append(occurrence(m, [[token.idx, token.idx + len(token.text)]], ["NOUN"]))
    pairs = [(0, 1), (1, 0), (0, 0), (0, 2)]
    auxiliary, lookup = relation_rows(m, doc, rows, pairs)
    vectors = {
        r["id"]: np.random.default_rng(i).normal(size=1024)
        for i, r in enumerate(rows + auxiliary)
    }
    spec = dict(rows=rows, pairs=pairs, lookup=lookup)
    for kind, width in WIDTHS.items():
        features = event_features(m, doc, spec, vectors, kind)
        assert features.shape == (4, width)
        assert not np.allclose(features[0], features[1])
    assert [r["state"] for r in pair_evidence(m, doc, rows, pairs)] == [
        "UNKNOWN",
        "UNKNOWN",
        "NONE",
        "ABSTAIN",
    ]
