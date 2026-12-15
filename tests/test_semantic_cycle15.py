"""Lossless native participant/scoping and bounded role-decision contracts."""

import copy
from pathlib import Path
import numpy as np
import pytest
from perception.atomspace import AtomSpace, identity
from perception.contracts import Message
from perception.registration_lattice import RegistrationLattice
from perception.native_answers import answers, role_readback, matches
from perception.role_decisions import candidates, features, assign
from perception.role_evidence import features as old_features
from experiments.semantic.cycle14_oracles import serialize, gold_sets
from experiments.semantic.cycle14_runtime import RUNTIME


def test_native_repeated_shared_and_discontinuous_participants_survive_restart(
    tmp_path,
):
    text = "Mira and Leo repaired and inspected pumps."
    msg = Message("m", "fixture", "author", "0", text, "context")
    ex = RegistrationLattice("high-recall", 512)
    doc = ex.parse(msg)

    def span(word):
        return [text.index(word), text.index(word) + len(word)]

    gold = dict(
        events=[
            dict(
                trigger=span(verb),
                arguments=[
                    dict(head=span("Mira"), role="ARG0"),
                    dict(head=span("Leo"), role="ARG0"),
                    dict(head=span("pumps"), role="ARG1"),
                ],
            )
            for verb in ["repaired", "inspected"]
        ]
    )
    with AtomSpace(tmp_path / "store", RUNTIME) as space:
        serialize(space, msg, gold)
        assert role_readback(space, msg, doc) == gold_sets(gold)
        # Additional discontinuous occurrence is a representation fixture, not an extraction answer.
        oid = "discontinuous"
        ref = identity("gold-ref", identity("gold-occ", "m", span("Mira")))
        space.apply(
            "discontinuous",
            [
                [
                    "Occurrence",
                    oid,
                    "m",
                    [span("Mira"), span("Leo")],
                    "Mira … Leo",
                    ["COORDINATION"],
                ],
                ["Reference", oid, ref, "COORDINATION", "m"],
            ],
        )
        before = answers(space, "context")
        assert len(before["answers"]) == 2
        assert all(
            len([b for b in a["bindings"] if b["role"] == "external:ARG0"]) == 2
            for a in before["answers"]
        )
        assert any(
            len(o["components"]) == 2
            for a in before["answers"]
            for b in a["bindings"]
            for o in b["occurrences"]
        )
    with AtomSpace(tmp_path / "store", RUNTIME) as space:
        assert answers(space, "context") == before
        eid = before["answers"][0]["active_evidence"][0]
        space.apply("withdraw", [], [["Active", eid]])
        assert all(
            eid not in a["active_evidence"]
            for a in answers(space, "context")["answers"]
        )


def test_required_structured_fields_are_not_wildcards():
    expected = dict(
        event="e1",
        predicate="repair",
        bindings=[
            {"role": "agent", "participant": "mira"},
            {"role": "patient", "participant": "pump"},
        ],
        polarity="POSITIVE",
        attribution="DIRECT",
        modality="ASSERTED",
        active_evidence=["e"],
    )
    assert matches(expected, expected)
    for field in ["event", "polarity", "attribution", "modality", "active_evidence"]:
        wrong = copy.deepcopy(expected)
        wrong[field] = "UNKNOWN"
        assert not matches(wrong, expected)
    wrong = copy.deepcopy(expected)
    wrong["bindings"][0]["participant"] = "pump"
    wrong["bindings"][1]["participant"] = "mira"
    assert not matches(wrong, expected)


def test_full_width_reuses_exact_syntax_and_compressed_contract():
    msg = Message(
        "m", "fixture", "author", "0", "Mira repaired three pumps yesterday.", "context"
    )
    ex = RegistrationLattice("high-recall", 512)
    doc, rows, _, _ = ex.extract(msg)
    t = next(t.i for t in doc if t.text == "repaired")
    broad = candidates(doc, rows, t, "registered")
    old = candidates(doc, rows, t, "entity")
    assert set(old) <= set(broad)
    assert next(t.i for t in doc if t.text == "yesterday") in broad
    vectors = np.random.default_rng(15).normal(size=(len(doc), 1024))
    pairs = [(t, h) for h in broad]
    compressed = features(doc, pairs, vectors, "compressed")
    full = features(doc, pairs, vectors, "full")
    np.testing.assert_array_equal(compressed, old_features(doc, pairs, vectors, True))
    np.testing.assert_array_equal(full[:, :60], compressed[:, :60])
    assert full.shape == (len(pairs), 4156)
    np.testing.assert_array_equal(full[0, 60:1084], vectors[t])


def test_assignment_can_reconsider_a_label_and_never_pretruncates_heads():
    msg = Message(
        "m", "fixture", "author", "0", "Mira and Leo repaired pumps.", "context"
    )
    doc = RegistrationLattice().parse(msg)
    trigger = next(t.i for t in doc if t.text == "repaired")
    heads = [next(t.i for t in doc if t.text == name) for name in ["Mira", "Leo"]]
    evidence = [
        dict(
            choices=[
                dict(state="UNATTACHED", roles=[], score=0.0),
                dict(state="UNRESOLVED", roles=[], score=0.0),
                dict(state="ATTACHED", roles=[label], score=0.2),
                dict(state="ATTACHED", roles=[other], score=0.19),
            ]
        )
        for label, other in [("ARG0", "ARG1"), ("ARG1", "ARG0")]
    ]
    independent, _, _ = assign(doc, trigger, heads, evidence, "independent")
    joint, _, receipt = assign(doc, trigger, heads, evidence, "joint")
    assert independent[0]["roles"] != independent[1]["roles"]
    assert joint[0]["roles"] == joint[1]["roles"]
    assert receipt["solver"] == "exact" and receipt["approximation_gap"] == 0
    assert receipt["nonneutral_factor_evaluations"] > 0


def test_monitor_scan_failure_is_observed_and_not_zero(monkeypatch, tmp_path):
    from experiments.semantic.cycle15_supervise import disk_bytes

    events = []
    original = Path.lstat

    def broken(path, *args, **kwargs):
        if path == tmp_path:
            raise FileNotFoundError("injected monitor loss")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", broken)
    with pytest.raises(FileNotFoundError):
        disk_bytes(tmp_path, events.append)
    assert events and "injected monitor loss" in events[0]["error"]


def test_large_role_hypotheses_roundtrip_without_raising_native_string_limit(tmp_path):
    from perception.role_decisions import pack_hypothesis, unpack_hypothesis

    record = dict(
        contract="role-assignments-v15.1",
        frames=[dict(trigger=i, alternatives=["x" * 1000] * 8) for i in range(12)],
    )
    payload = pack_hypothesis(record)
    assert len(payload[1]) > 1
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        space.apply(
            "hypothesis",
            [
                [
                    "Proposal",
                    "large",
                    "ROLE_ASSIGNMENTS_V15",
                    "m",
                    payload,
                    "HYPOTHESES_NOT_SUPPORT",
                ]
            ],
        )
        assert unpack_hypothesis(space.atoms("Proposal")[0][4]) == record
        assert not space.atoms("Support")
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        assert unpack_hypothesis(space.atoms("Proposal")[0][4]) == record
