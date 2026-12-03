import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from perception.concept_memory import (
    ConceptMemory,
    ConflictError,
    MemoryBackend,
    SQLiteBackend,
    StaleViewError,
    ViewContract,
    checked_events,
)
from perception.contracts import UNKNOWN
from perception.metric_learning import (
    canonical_metric_factor,
    metric_cosine,
    psd_factor,
)
from perception.representations import unit


@pytest.fixture(params=["memory", "sqlite"])
def memory(request, tmp_path):
    return ConceptMemory(
        MemoryBackend()
        if request.param == "memory"
        else SQLiteBackend(tmp_path / "concepts.db")
    )


def contract(revision="v1", transform_id="original", width=3):
    return ViewContract(
        "model",
        revision,
        "12",
        "first-target",
        "context-target",
        "unit",
        width,
        "float64",
        transform_id,
    )


def register(memory):
    memory.register_existing(
        "sense:a",
        ["bank", "shore"],
        ["edge of a river"],
        {"source": "dictionary", "external_id": "a"},
    )
    memory.register_existing(
        "sense:b",
        ["bank"],
        ["financial institution"],
        {"source": "dictionary", "external_id": "b"},
    )


def test_memory_symbolic_identity_aliases_versions_and_hypotheses(memory):
    register(memory)
    memory.put_view("sense:a", "native", contract(), [1, 0, 0], {"input": "a"})
    memory.put_view("sense:b", "native", contract(), [1, 0, 0], {"input": "b"})
    assert set(memory.snapshot()["concepts"]) == {"sense:a", "sense:b"}
    memory.hypotheses(
        "hypothesis:query", ["sense:a", UNKNOWN], "UNRESOLVED", {"source": "query"}
    )
    assert UNKNOWN not in memory.snapshot()["concepts"]
    assert memory.get_view("sense:a", "missing") is None
    with pytest.raises(ValueError):
        memory.register_existing(
            UNKNOWN, ["unknown"], [], {"source": "x", "external_id": "x"}
        )
    with pytest.raises(KeyError):
        memory.put_view("new", "native", contract(), [0, 1, 0], {"input": "new"})
    with pytest.raises(ConflictError):
        memory.register_existing(
            "sense:a", ["bank"], [], {"source": "dictionary", "external_id": "a"}
        )
    memory.register_existing(
        "sense:a",
        ["bank", "shore"],
        ["updated definition"],
        {"source": "dictionary", "external_id": "a"},
        expected_version=1,
    )
    assert len(memory.snapshot()["concept_history"]["sense:a"]) == 2
    assert memory.get_view("sense:a", "native")["vector"] == [1, 0, 0]


def test_memory_derived_upgrade_retirement_and_rollback(memory):
    register(memory)
    source = contract()
    original = memory.put_view("sense:a", "native", source, [1, 0, 0], {"input": "a"})
    target = replace(source, transform_id="map:v1", width=2)
    memory.register_transform("map:v1", source, target, "a" * 64)
    derived = memory.put_view(
        "sense:a", "transferred", target, [0.8, 0.2], {"map": "v1"}, parent=original
    )
    assert memory.get_view("sense:a", "transferred", target)["concept_id"] == "sense:a"
    upgraded = memory.put_view(
        "sense:a", "native", contract("v2"), [0, 1, 0], {"input": "a", "model": "v2"}
    )
    with pytest.raises(StaleViewError):
        memory.get_view("sense:a", "native", source)
    # Derived version remains bound to its retained immutable original.
    assert memory.get_view("sense:a", "transferred")["parent"] == original
    memory.rollback_view("sense:a", "native", original)
    assert memory.get_view("sense:a", "native", source)["id"] == original
    assert (
        upgraded in memory.snapshot()["views"] and derived in memory.snapshot()["views"]
    )
    memory.retire_transform("map:v1")
    with pytest.raises(StaleViewError):
        memory.get_view("sense:a", "transferred")
    with pytest.raises(StaleViewError):
        memory.rollback_view("sense:a", "transferred", derived)
    assert memory.get_view("sense:a", "native")["vector"] == [1, 0, 0]


def test_memory_serialization_restart_and_corruption(memory, tmp_path):
    register(memory)
    memory.put_view("sense:a", "native", contract(), [0.1, 0.2, 0.3], {"input": "a"})
    encoded = memory.export()
    copy = ConceptMemory(SQLiteBackend(tmp_path / "restored.db"))
    assert copy.restore(encoded) == memory.snapshot()["head"]
    restarted = ConceptMemory(SQLiteBackend(tmp_path / "restored.db"))
    assert restarted.export() == encoded
    assert restarted.snapshot() == memory.snapshot()
    events = json.loads(encoded)
    events[0]["payload"]["value"]["aliases"] = ["tampered"]
    empty = ConceptMemory(MemoryBackend())
    with pytest.raises(ValueError):
        empty.restore(json.dumps(events))
    assert empty.backend.events() == []


def test_memory_atomic_concurrent_writer_and_reads(memory):
    register(memory)
    head = memory.snapshot()["head"]
    payload = dict(
        kind="hypothesis",
        value=dict(id="hypothesis:test", candidates=[UNKNOWN], decision="ABSTAIN"),
    )

    def update(_):
        try:
            return memory.backend.append(payload, head)
        except ConflictError:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(update, range(8)))
    assert sum(v is not None for v in values) == 1
    with ThreadPoolExecutor(max_workers=8) as executor:
        snapshots = list(executor.map(lambda _: memory.snapshot(), range(20)))
    assert all(v == snapshots[0] for v in snapshots)
    assert checked_events(memory.backend.events()) == snapshots[0]["head"]


def test_memory_rejects_nonfinite_wrong_width_and_stale_parent(memory):
    register(memory)
    for vector in ([1, 2], [1, 2, float("nan")], [1, 2, float("inf")]):
        with pytest.raises(ValueError):
            memory.put_view("sense:a", "native", contract(), vector, {"input": "a"})
    original = memory.put_view(
        "sense:b", "native", contract(), [1, 0, 0], {"input": "b"}
    )
    target = contract(transform_id="t")
    memory.register_transform("t", contract(), target, "b" * 64)
    with pytest.raises(StaleViewError):
        memory.put_view(
            "sense:a", "derived", target, [1, 0, 0], {"input": "a"}, parent=original
        )


@pytest.mark.parametrize("kind", ["diagonal", "lowrank", "full"])
def test_metric_bounds_cosine_and_orthogonal_invariance(kind):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    width = 8
    params = {
        "diagonal": [torch.tensor(rng.normal(size=width) * 100)],
        "lowrank": [
            torch.tensor(rng.normal(size=width) * 100),
            torch.tensor(rng.normal(size=(width, 3)) * 100),
        ],
        "full": [torch.tensor(rng.normal(size=(width, width)) * 100)],
    }[kind]
    raw = psd_factor(params, kind, width).numpy()
    factor, diagnostic = canonical_metric_factor(raw)
    metric = raw @ raw.T
    assert np.allclose(factor @ factor.T, metric, atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(metric)
    assert eigenvalues.min() >= 1e-4 and eigenvalues.max() / eigenvalues.min() <= 1e4
    x, y = rng.normal(size=(10, width)), rng.normal(size=(6, width))
    reference = (x @ metric @ y.T) / np.sqrt(
        np.einsum("ij,jk,ik->i", x, metric, x)[:, None]
        * np.einsum("ij,jk,ik->i", y, metric, y)[None, :]
    )
    assert np.allclose(metric_cosine(x, y, factor), reference, atol=1e-10)
    rotation = np.linalg.qr(rng.normal(size=(width, width)))[0]
    assert np.allclose(
        unit(x) @ unit(y).T, unit(x @ rotation) @ unit(y @ rotation).T, atol=1e-12
    )


def test_teacher_fusion_matches_training_standardized_scores():
    from experiments.semantic.cycle8_student import analytic, fuse

    rng = np.random.default_rng(8)
    q, p = [rng.normal(size=(20, 8)) for _ in range(3)], [
        rng.normal(size=(11, 8)) for _ in range(3)
    ]
    scales, means = [0.2, 0.3, 0.4], [0.1, -0.1, 0.2]
    fused = fuse(q, scales) @ fuse(p, scales).T - np.mean(np.array(means) / scales)
    direct = np.mean(
        [(unit(x) @ unit(y).T - m) / s for x, y, m, s in zip(q, p, means, scales)],
        axis=0,
    )
    assert np.allclose(fused, direct, atol=1e-12)
    w, b = analytic(unit(q[0]), fuse(q, scales), "orthogonal")
    assert w.shape == (8, 24) and b.shape == (24,)
    assert np.allclose(w @ w.T, np.eye(8), atol=1e-12)


def test_finite_observations_cannot_invent_ids_predicates_or_scope():
    from perception.constrained_observations import classify, inventory, validate

    occurrences = inventory("source:one", "A is part of B", [(0, 1), (13, 14)])
    a, b = [o["id"] for o in occurrences]
    result = classify(occurrences, [(a, b)], ["P361"], [[3.0, 1.0]], "model:v1")
    assert result[0]["predicate"] == "P361"
    assert result[0]["source_id"] == "source:one"
    assert result[0]["evidence_span"] == [0, 14]
    assert result[0]["constraint"] == "finite-candidate-classification"
    assert result[0]["polarity"] == "UNKNOWN" and not result[0]["asserted_world_fact"]
    assert (
        classify(occurrences, [(a, b)], ["P361"], [[1.0, 3.0]], "model:v1")[0][
            "predicate"
        ]
        == "NONE"
    )
    for relation in (
        dict(subject="invented", object=b, predicate="P361"),
        dict(subject=a, object=b, predicate="invented"),
        dict(subject=a, object=b, predicate="P361", polarity="positive"),
    ):
        with pytest.raises(ValueError):
            validate(dict(relations=[relation]), occurrences, ["P361"], "model:v1")
    with pytest.raises(ValueError):
        classify(occurrences, [(a, b)], ["P361"], [[1.0, float("nan")]], "model:v1")
    assert occurrences != inventory("source:two", "A is part of B", [(0, 1), (13, 14)])


def test_blocked_search_stable_ties_and_adaptive_budget_control():
    from experiments.semantic.cycle8_benchmark import exact_top
    from experiments.semantic.cycle8_width import WIDTHS, route

    rng = np.random.default_rng(23)
    scores = np.round(rng.normal(size=(8, 100)), 1)
    scores[0] = 0
    assert np.array_equal(
        exact_top(scores), np.argsort(-scores, axis=1, kind="stable")[:, :20]
    )
    features = [np.zeros((100, 6)) for _ in WIDTHS]
    choices = route(features, [], 0.1, "global", 7, [0.5, 0.5, 0.5, 0.5], [0] * 4)
    # Quantile allocation is within one query per stage of its frozen target.
    expected = np.array([0.5, 0.25, 0.125, 0.0625, 0.0625]) * 100
    assert np.max(abs(np.bincount(choices, minlength=5) - expected)) <= 1


def test_calibration_padding_preserves_multigold_and_failed_input_mass():
    from experiments.semantic.cycle8_calibration import conditional

    result = dict(
        candidate_scores=np.array([[0.4, 0.4, -np.inf], [-np.inf, -np.inf, -np.inf]])
    )
    p = conditional(result, 0.1)
    assert np.array_equal(p[0], [0.5, 0.5, 0])
    assert np.array_equal(p[1], [0, 0, 0])


def test_metric_factorial_keeps_declared_fixed_parts():
    pytest.importorskip("torch")
    from experiments.semantic.cycle8_metric import train

    rng = np.random.default_rng(1)
    q = rng.normal(size=(24, 6))
    p = q.copy()
    n = -q
    linear = np.eye(6)
    bias = np.zeros(6)
    fixed_map, diagnostic = train(q, p, n, q, q, linear, bias, "diagonal", 0, steps=4)
    assert np.array_equal(fixed_map["linear"], linear)
    assert np.isfinite(diagnostic["losses"]).all()
    fixed_metric, _ = train(q, p, n, q, q, linear, bias, "map", 0, steps=4)
    assert np.array_equal(fixed_metric["factor"], np.eye(6))


def test_paired_checkpoint_resume_never_resets_budget_or_counts_partial_stage(tmp_path):
    from perception.paired_checkpoint import PairedCheckpoint

    identity = dict(
        pair_ids=["a", "b", "c"],
        models=["family1:revision", "family2:revision"],
        width=4,
        precision="float32",
        budget_seconds=60,
    )
    checkpoint = PairedCheckpoint(tmp_path, identity, now=100)
    checkpoint.put(
        identity["models"][0], ["a", "b"], np.ones((2, 4), np.float32), now=110
    )
    with pytest.raises(ValueError):
        checkpoint.complete_stage(["a", "b"])
    resumed = PairedCheckpoint(tmp_path, identity, now=150)
    assert resumed.state["deadline_epoch"] == 160
    resumed.put(
        identity["models"][1], ["a", "b"], np.ones((2, 4), np.float32) * 2, now=150
    )
    assert resumed.complete_stage(["a", "b"])["complete"]
    with pytest.raises(TimeoutError):
        resumed.put(identity["models"][0], ["c"], np.ones((1, 4), np.float32), now=161)
    with pytest.raises(ValueError):
        PairedCheckpoint(tmp_path, dict(identity, budget_seconds=120), now=150)
    with pytest.raises(ValueError):
        resumed.put(identity["models"][0], ["a"], np.ones((1, 4), np.float32), now=151)
    shard = next(tmp_path.glob("shard-*.npy"))
    values = np.load(shard)
    values[0, 0] += 1
    np.save(shard, values)
    with pytest.raises(ValueError):
        resumed.verify()


def test_episodic_snapshot_reads_cannot_use_future_versions(tmp_path):
    import sqlite3

    from experiments.semantic.cycle8_active import dispatch

    db = sqlite3.connect(tmp_path / "episodic.db")
    db.execute(
        "CREATE TABLE snapshots (dialogue TEXT,turn INTEGER,state TEXT,version TEXT)"
    )
    db.execute(
        "INSERT INTO snapshots VALUES (?,?,?,?)", ("d", 1, '{"slot":"old"}', "v1")
    )
    db.execute(
        "INSERT INTO snapshots VALUES (?,?,?,?)", ("d", 3, '{"slot":"future"}', "v3")
    )
    row = dict(dialogue="d", turn=2, version="v1", base={})
    assert dispatch(db, row, "episodic") == {"slot": "old"}
    with pytest.raises(ValueError):
        dispatch(db, dict(row, version="v3"), "episodic")
    db.close()


def test_paired_checkpoint_binds_row_ids_and_preserves_original_budget(tmp_path):
    from perception.paired_checkpoint import PairedCheckpoint

    identity = dict(
        pair_ids=["a", "b"],
        models=["one", "two"],
        width=2,
        precision="float32",
        budget_seconds=60,
    )
    with pytest.raises(ValueError):
        PairedCheckpoint(
            tmp_path / "duplicate-models",
            dict(identity, models=["one", "two", "one"]),
            now=100,
        )
    directory = tmp_path / "shards"
    checkpoint = PairedCheckpoint(directory, identity, now=100)
    identity["pair_ids"].append("unexpected")
    assert checkpoint.identity["pair_ids"] == ["a", "b"]
    checkpoint.put("one", ["a"], np.ones((1, 2), np.float32), now=110)
    shard = next(directory.glob("shard-*.json"))
    original = shard.read_text()
    record = json.loads(original)
    record["pair_ids"] = ["b"]
    shard.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="binding changed"):
        checkpoint.verify()
    shard.write_text(original)
    identity_path = directory / "identity.json"
    state = json.loads(identity_path.read_text())
    state["deadline_epoch"] += 1
    identity_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="deadline was altered"):
        PairedCheckpoint(directory, checkpoint.identity, now=120)
    identity_path.unlink()
    with pytest.raises(ValueError, match="cannot reset a budget"):
        PairedCheckpoint(directory, checkpoint.identity, now=120)


def test_relation_factors_are_neutral_when_absent_and_failures_are_errors():
    from experiments.semantic.cycle8_relations import infer, macro_interval, summary

    rows = [
        dict(
            id="d",
            pairs=[["a", "b"], ["b", "a"]],
            targets=[[0], [1]],
            logits=np.array([[2.0, 0.0, -1.0], [0.0, 2.0, -1.0]]),
            failed=False,
        )
    ]
    table = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    neutral, diagnostic = infer(rows, table, 1.0, 1.0, "automatic", "neutral", "factor")
    unary, _ = infer(rows, table, 1.0, 1.0, "automatic", "neutral", "unary")
    assert diagnostic["nonneutral_factor_count"] == 0
    assert np.allclose(
        [r["probability"] for r in neutral],
        [r["probability"] for r in unary],
        atol=1e-10,
    )
    supported, diagnostic = infer(
        rows, table, 1.0, 1.0, "automatic", "supported", "factor"
    )
    assert diagnostic["independently_informative_graphs"] == 1
    assert diagnostic["maximum_exact_bp_marginal_error"] <= 1e-9
    failed = [dict(r, failed=True, targets=[2]) for r in supported]
    metrics, correct = summary(failed)
    assert (
        np.array_equal(correct, [0, 0])
        and metrics["nll"] > 20
        and metrics["brier"] == 2
    )
    # A complete document cohort must remain serializable at the report boundary.
    cohort = [dict(supported[i % 2], document=f"document-{i // 4}") for i in range(20)]
    interval = macro_interval(np.ones(20), np.zeros(20), cohort)
    exported = json.loads(json.dumps(interval, allow_nan=False))
    assert exported["adequate"] is True and exported["estimate"] == 1.0


def test_cost_uncertainty_uses_total_cost_and_preserves_constant_saving():
    from experiments.semantic.cycle8_statistics import cost_saving

    rows = [dict(document=str(i // 2), expression=str(i // 4)) for i in range(24)]
    reference = np.arange(1, 25, dtype=float)
    treatment = reference / 2
    result = cost_saving(treatment, reference, rows, family=3)
    assert result["estimate"] == pytest.approx(0.5)
    assert all(
        v["adjusted"] == [0.5, 0.5] and v["adequate"] for v in result["groups"].values()
    )
    treatment[-1] = 100
    result = cost_saving(treatment, reference, rows, family=3)
    assert result["estimate"] == pytest.approx(1 - treatment.sum() / reference.sum())
    assert result["estimate"] != pytest.approx(np.mean(1 - treatment / reference))
    with pytest.raises(ValueError):
        cost_saving(treatment, np.zeros(24), rows)


def test_extraction_report_accepts_success_records_with_null_error(
    tmp_path, monkeypatch
):
    from experiments.semantic import cycle8_relations as relations
    from perception.contracts import digest

    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs/semantic-perception").mkdir(parents=True)
    root = tmp_path / "evidence"
    root.mkdir()
    source, corpus = [], {}
    for split in ("calibration", "development", "final"):
        row = dict(
            id=split,
            split=split,
            occurrences=[
                dict(id="a", start=0, end=1),
                dict(id="b", start=2, end=3),
            ],
            pairs=[["a", "b"]],
        )
        source.append(row)
        corpus[split] = [
            dict(
                id=split,
                labels=dict(
                    clusters=[
                        dict(mentions=[dict(start=0, end=1)]),
                        dict(mentions=[dict(start=2, end=3)]),
                    ],
                    relations=[dict(subject=0, object=1, predicate="P17")],
                ),
            )
        ]
        for arm in ("conservative", "parser", "coref", "unconstrained", "constrained"):
            directory = root / ("relations-" + arm)
            directory.mkdir(exist_ok=True)
            record = dict(
                status="VALID", relations=[], clusters=[], seconds=0.0, error=None
            )
            (directory / (digest(split) + ".json")).write_text(json.dumps(record))
    monkeypatch.setattr(relations, "load", lambda *_: corpus)
    monkeypatch.setattr(
        relations, "inputs", lambda *_: (source, dict(predicates=["P17"]))
    )
    relations.extraction(root, True)
    report = json.loads((root / "extraction-results.json").read_text())
    assert len(report["cells"]) == 18
    for split in corpus:
        assert report["cells"]["gold/" + split]["relation_f1"] == 1.0
        automatic = report["cells"]["constrained/" + split]
        assert automatic["counts"]["valid"] == 1
        assert automatic["counts"]["unsupported_reference_packets"] == 0
        assert automatic["relation_f1"] == 0.0
