import numpy as np
import pytest

from perception.active import ConditionalEvidencePolicy, EvidenceAction
from perception.contracts import UNKNOWN
from perception.factor_graph import Factor, FactorGraph, Variable
from perception.representations import unit
from perception.spectral import (
    Spectrum,
    compose,
    conditioned_map,
    householder,
    ordered_psd_basis,
    procrustes,
)
from perception.structured_observations import validate_observations


def test_rare_event_bounds_widen_with_multiplicity_and_zero_coverage_is_unavailable():
    from experiments.semantic.cycle7_metrics import ratio_interval

    rows = [dict(document=str(i // 10), expression=str(i // 5)) for i in range(100)]
    ordinary = ratio_interval(np.zeros(100), np.ones(100), rows)
    adjusted = ratio_interval(np.zeros(100), np.ones(100), rows, family=12)
    assert (
        0 < ordinary["conservative_envelope"][1] < adjusted["conservative_envelope"][1]
    )
    absent = ratio_interval(np.zeros(100), np.zeros(100), rows, family=12)
    assert absent["value"] is None and absent["conservative_envelope"] is None
    assert not any(v["adequate"] for v in absent["groups"].values())


def test_spectral_identity_rotation_and_native_reconstruction():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 16)) * np.geomspace(0.01, 5, 16) + 2
    rotation = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    y = x @ rotation + 3
    sx, sy = Spectrum.fit(x), Spectrum.fit(y)
    assert np.array_equal(sx.operator(0), np.eye(16))
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        mapping = conditioned_map(x, y, sx, sy, alpha, alpha)
        assert np.allclose(x @ mapping["linear"] + mapping["offset"], y, atol=1e-8)
        conditioned = (x - sx.mean) @ mapping["conditioned"]
        assert np.allclose(
            conditioned, (y - sy.mean) @ mapping["target_operator"], atol=1e-8
        )
    q, p = x[:50], x[50:100]
    assert np.allclose(
        unit(q) @ unit(p).T, unit(q @ rotation) @ unit(p @ rotation).T, atol=1e-12
    )


def test_spectral_floors_repeated_subspaces_and_affine_paths():
    x = np.tile(np.arange(8), (20, 1))
    spec = Spectrum.fit(x)
    for alpha in (0, 0.5, 1):
        assert np.isfinite(spec.operator(alpha)).all()
    assert spec.diagnostics()["effective_rank"] == 0
    rng = np.random.default_rng(0)
    previous = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    _, basis = ordered_psd_basis(np.eye(8), previous)
    assert np.allclose(abs(basis.T @ previous), np.eye(8), atol=1e-10)
    a, b, c, d = (
        rng.normal(size=(8, 8)),
        rng.normal(size=8),
        rng.normal(size=(8, 8)),
        rng.normal(size=8),
    )
    linear, offset = compose((a, b), (c, d))
    assert np.allclose((x @ a + b) @ c + d, x @ linear + offset)
    assert np.allclose(
        (x[0] - x[1]) @ linear, ((x @ a + b) @ c + d)[0] - ((x @ a + b) @ c + d)[1]
    )


def test_householder_parity_and_rectangular_rank():
    rng = np.random.default_rng(1)
    for count in (1, 8, 32, 128):
        rotation = householder(rng.normal(size=(count, 16)))
        assert np.allclose(rotation.T @ rotation, np.eye(16), atol=1e-12)
        assert np.isclose(np.linalg.det(rotation), (-1) ** count)
    with pytest.raises(ValueError):
        householder(np.zeros((1, 16)))
    x, y = rng.normal(size=(100, 16)), rng.normal(size=(100, 8))
    a = procrustes(x, y)
    assert a.shape == (16, 8) and np.linalg.matrix_rank(a) == 8
    assert np.allclose(a.T @ a, np.eye(8))
    assert not np.allclose(a @ a.T, np.eye(16))


def graph(cycle=False):
    variables = [
        Variable(
            str(i),
            ("sense", UNKNOWN),
            tuple(np.log([0.55 + 0.05 * i, 0.45 - 0.05 * i])),
            frozenset({f"unary-{i}"}),
        )
        for i in range(3)
    ]
    factors = [
        Factor(
            f"f-{i}",
            (str(i), str(i + 1)),
            np.array([[0.4, -0.1], [-0.2, 0.3]]),
            frozenset({f"relation-{i}"}),
            "compatibility",
        )
        for i in range(2)
    ]
    if cycle:
        factors.append(
            Factor(
                "closing",
                ("2", "0"),
                np.array([[0.1, 0], [0, 0.1]]),
                frozenset({"closing-evidence"}),
                "compatibility",
            )
        )
    return FactorGraph(variables, factors)


def test_tree_marginals_match_exact_and_absent_evidence_neutral():
    model = graph()
    exact, bp = model.exact(), model.belief_propagation()
    assert bp["converged"]
    for v in exact["marginals"]:
        assert np.allclose(exact["marginals"][v], bp["marginals"][v], atol=1e-9)
    neutral = Factor("absent", ("0", "2"), np.zeros((2, 2)), frozenset(), "unobserved")
    other = FactorGraph(
        list(model.variables.values()), model.factors + (neutral,)
    ).exact()
    for v in exact["marginals"]:
        assert np.allclose(exact["marginals"][v], other["marginals"][v])
    assert set(model.decisions(exact["marginals"], 0.99).values()) == {"UNRESOLVED"}


def test_graph_deduplication_bounds_and_cyclic_approximation():
    model = graph(True)
    result = model.belief_propagation(maximum_iterations=1, tolerance=1e-15)
    assert not result["converged"] and result["residual"] > 0
    with pytest.raises(ValueError, match="state budget"):
        model.exact(maximum_states=4)
    repeated = Factor(
        "repeat", ("0", "1"), np.zeros((2, 2)), frozenset({"unary-0"}), "derived"
    )
    with pytest.raises(ValueError, match="counted twice"):
        FactorGraph(list(model.variables.values()), (repeated,))
    result = model.belief_propagation()
    assert result["converged"]
    # Approximation error is measured, not assumed zero on cycles.
    error = max(
        np.max(abs(result["marginals"][v] - model.exact()["marginals"][v]))
        for v in model.variables
    )
    assert 0 < error < 0.01


def test_active_policy_cost_permissions_redundancy_and_unknown_outcomes():
    local = EvidenceAction(
        "lookup",
        "episodic-retrieval",
        0.1,
        "local-memory",
        "local",
        (("useful", 0.5, 0.1), ("miss", 0.5, 0.5)),
        "empty retrieval",
        frozenset({"packet-1"}),
    )
    ask = EvidenceAction(
        "ask",
        "clarification",
        0.01,
        "user",
        "explicit",
        (("answer", 1, 0.01),),
        "no response",
    )
    oracle = EvidenceAction(
        "oracle",
        "clarification",
        0,
        "simulation",
        "oracle-simulation",
        (("gold", 1, 0),),
        "not an observed answer",
    )
    policy = ConditionalEvidencePolicy()
    assert policy.choose([local, ask, oracle], 0.8, 0.2) == local
    assert policy.choose([local, ask], 0.8, 0.2, explicit_permissions={"ask"}) == ask
    assert policy.choose([local], 0.8, 0.2, observed_ids={"packet-1"}) is None
    assert policy.choose([local], 0.2, 0.2) is None
    with pytest.raises(ValueError, match="sum to one"):
        EvidenceAction(
            "bad", "widen", 0.1, "encoder", "local", (("success", 0.5, 0.1),), "failure"
        )


def test_generated_observations_require_real_occurrences_and_preserve_scope():
    text = "Alice said Alice might not go."
    payload = {
        "spans": [
            {
                "text": "Alice",
                "occurrence": 1,
                "kind": "ENTITY",
                "modality": "quoted",
                "polarity": "negative",
                "confidence": 0.7,
            }
        ],
        "relations": [],
    }
    value = validate_observations(payload, text, "turn-1", "pinned-model")
    span = value["spans"][0]
    assert span["start"] == 11 and span["end"] == 16
    assert span["modality"] == "quoted" and not span["provenance"]["asserted_fact"]
    with pytest.raises(ValueError, match="Ambiguous"):
        validate_observations({"spans": [{"text": "Alice"}]}, text, "turn-1", "model")
    with pytest.raises(ValueError, match="Hallucinated"):
        validate_observations({"spans": [{"text": "Bob"}]}, text, "turn-1", "model")
    with pytest.raises(ValueError, match="retraction"):
        validate_observations(
            {"spans": [], "retractions": ["prior"]}, text, "turn-1", "model"
        )


def test_fresh_score_multigold_ties_and_missing_inputs():
    from experiments.semantic.cycle7_evaluate import score

    inventory = [dict(id="a"), dict(id="b"), dict(id="c")]
    rows = [
        dict(
            id="1",
            expression="word",
            document="d1",
            target="b",
            targets=["b", "c"],
            candidates=["a", "b", "c"],
        ),
        dict(
            id="2",
            expression="word",
            document="d2",
            target="a",
            targets=["a"],
            candidates=["a", "b"],
        ),
        dict(
            id="3",
            expression="other",
            document="d3",
            target=UNKNOWN,
            targets=[],
            candidates=["a"],
        ),
    ]
    result = score(
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        rows,
        inventory,
        query_valid=np.array([True, False, True]),
    )
    assert result["rr"][0] == 0.5  # Equal scores tie by stable concept ID.
    assert result["correct"][0] == 0
    assert result["rr"][1] == result["correct"][1] == 0  # Failed query is not dropped.
    assert np.isnan(result["rr"][2])  # Unknown is a separate retrieval endpoint.
    assert result["summary"]["known"] == 2


def test_router_folds_preserve_both_grouping_axes():
    from experiments.semantic.cycle7_width import folds

    rows = [
        dict(id=str(i), document=d, expression=e)
        for i, (d, e) in enumerate([("d1", "x"), ("d1", "y"), ("d2", "y"), ("d3", "z")])
    ]
    assignment = folds(rows)
    assert len(set(assignment[:3])) == 1
    assert np.array_equal(assignment, folds(rows))


def test_final_lock_rejects_mutated_artifact(tmp_path, monkeypatch):
    import json

    from experiments.semantic.cycle6_corpus import sha
    from experiments.semantic.cycle7_lock import freeze, verify_final_locks

    for name in ("sealed-final-labels.json", "sgd-sealed-labels.json"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="inaccessible"):
        freeze(tmp_path)
    source = tmp_path / "selection.json"
    source.write_text("{}")
    payload = tmp_path / "observation.json"
    payload.write_text('{"valid":true}')
    evidence = tmp_path / "evidence-file-lock.json"
    evidence.write_text(json.dumps(dict(files={"observation.json": sha(payload)})))
    value = json.dumps(
        dict(
            sources={
                "selection.json": sha(source),
                "evidence-file-lock.json": sha(evidence),
            }
        )
    ).encode()
    for name in ("selection-lock.json", "calibration-lock.json"):
        (tmp_path / name).write_bytes(value)
    monkeypatch.setattr(
        "experiments.semantic.cycle7_lock.subprocess.check_output",
        lambda *a, **k: value,
    )
    verify_final_locks(tmp_path)
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="Locked artifact changed"):
        verify_final_locks(tmp_path)
    source.write_text("{}")
    payload.write_text('{"valid":false}')
    with pytest.raises(ValueError, match="Locked evidence payload changed"):
        verify_final_locks(tmp_path)


def test_invalid_learned_observation_preserves_exact_baseline(tmp_path, monkeypatch):
    import gzip
    import json

    from experiments.semantic import cycle7_active as active
    from perception.contracts import digest

    base = dict(
        observation_id="turn",
        start=0,
        end=1,
        slot="slot",
        value="v",
        negated=False,
        modality=False,
        margin=1,
        alternatives=[],
    )
    dialogue = dict(
        id="dialogue",
        turns=[
            dict(id="previous", speaker="SYSTEM", text="earlier context"),
            dict(id="turn", speaker="USER", text="v"),
        ],
        labels={"turn": dict(state={"slot": ["v"]}, slots=[])},
    )
    monkeypatch.setattr(
        active,
        "load",
        lambda *a, **k: (
            {"train": [], "calibration": [], "development": [dialogue], "final": []},
            {},
        ),
    )
    monkeypatch.setattr(
        active,
        "inputs",
        lambda *a: [
            dict(
                id="turn",
                dialogue="dialogue",
                split="development",
                text="v",
                current_start=0,
            )
        ],
    )
    monkeypatch.setattr(active, "observations", lambda *a, **k: {"turn": [base.copy()]})

    class MustNotRelink:
        def __init__(self, *args):
            pass

        def link(self, *args):
            raise AssertionError("Invalid extraction changed baseline linking")

        def spans(self, *args):
            raise AssertionError("Invalid extraction changed baseline spans")

    monkeypatch.setattr(active, "Linker", MustNotRelink)
    for kind in ("coref", "generative"):
        folder = tmp_path / ("learned-" + kind)
        folder.mkdir()
        (folder / (digest("turn") + ".json")).write_text(
            json.dumps(
                dict(
                    id="turn",
                    status="INVALID_ABSTAIN",
                    error="malformed",
                    seconds=0.1,
                    observations=dict(spans=[], relations=[]),
                )
            )
        )
    folder = tmp_path / "sgd-parser"
    folder.mkdir()
    (folder / (digest("dialogue") + ".json.gz")).write_bytes(
        gzip.compress(json.dumps(dict(seconds=0.01, user_turns=1)).encode())
    )
    result = active.cohort(tmp_path, "development")[0]
    assert (
        result["f1"]["base"] == result["f1"]["coref"] == result["f1"]["generative"] == 1
    )
    assert (
        result["exact"]["base"]
        == result["exact"]["coref"]
        == result["exact"]["generative"]
        == 1
    )
