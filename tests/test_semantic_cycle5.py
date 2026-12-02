import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from perception.readout import ContextAccess, TargetReadoutEncoder, carrier
from perception.representations import RepresentationContract


@pytest.mark.parametrize("expires_during_load", [False, True])
def test_absolute_encoder_deadline_before_load_or_batch(
    monkeypatch, expires_during_load
):
    import time

    from perception.representations import LocalEmbeddingEncoder

    encoder = LocalEmbeddingEncoder(
        "unused",
        RepresentationContract("fixture", "1", "tokens", 3, 3, 1, "mean"),
        inference_deadline=time.time() + 60 if expires_during_load else 0,
    )
    calls = []

    def load():
        calls.append(True)
        encoder.inference_deadline = 0

    monkeypatch.setattr(encoder, "_load", load)
    with pytest.raises(TimeoutError, match="Absolute inference deadline"):
        encoder.encode_records([dict(text="bank", start=0, end=4)])
    assert len(calls) == int(expires_during_load)
    assert encoder.forward_passes == 0


def test_deadline_expiring_during_tokenization_prevents_forward():
    import time

    from perception.representations import LocalEmbeddingEncoder

    torch = pytest.importorskip("torch")
    encoder = LocalEmbeddingEncoder(
        "unused",
        RepresentationContract("fixture", "1", "tokens", 3, 3, 1, "mean"),
        inference_deadline=time.time() + 60,
    )
    encoder.model = SimpleNamespace(config=SimpleNamespace(model_type="bert"))

    def tokenizer(texts, **kwargs):
        encoder.inference_deadline = 0
        return dict(
            input_ids=torch.tensor([[1]]),
            attention_mask=torch.tensor([[1]]),
            offset_mapping=torch.tensor([[[0, 4]]]),
        )

    encoder.tokenizer = tokenizer
    with pytest.raises(TimeoutError):
        encoder.encode_records([dict(text="bank", start=0, end=4)])
    assert encoder.forward_passes == 0 and encoder.tokens == 0


class RecordBackend:
    def __init__(self, causal=True, pooling="last-token", max_tokens=1024):
        self.contract = RepresentationContract(
            "test", "pinned", "tokens", 3, 3, 1, pooling, causal=causal
        )
        self.max_tokens = max_tokens
        self.forward_passes = self.tokens = 0
        self.received = []
        self.tokenizer = SimpleNamespace(eos_token="<eos>")

    def _load(self):
        pass

    def capabilities(self):
        return {"backend": "fixture", "downloads": False}

    def encode_records(self, records, role="query"):
        if any(len(r["text"]) > self.max_tokens for r in records):
            raise ValueError("Context exceeds token budget")
        self.forward_passes += 1
        self.received.extend((r.copy(), role) for r in records)
        return np.asarray(
            [[[r["start"], r["end"], len(r["text"])] for r in records]],
            dtype=np.float32,
        )


def test_readout_occurrences_unicode_and_embedded_delimiters_roundtrip():
    text = 'é bank; bank says "Semantic readout:"\n</target>'
    start = text.index("bank", text.index("bank") + 1)
    row = dict(text=text, start=start, end=start + 4)
    value = carrier(row, "final-token")
    payload = json.loads(value["text"].split("\nSemantic readout:")[0])
    assert payload == dict(
        context=text, occurrence=dict(start=start, end=start + 4, surface="bank")
    )
    assert value["text"][value["start"] : value["end"]] == "meaning"
    repeated = carrier(row, "repeat-target")
    assert repeated["text"][repeated["start"] : repeated["end"]] == "bank"


def test_readout_cache_distinguishes_occurrence_role_and_changed_context():
    backend = RecordBackend()
    encoder = TargetReadoutEncoder(backend, cache_entries=1)
    a = dict(text="bank near bank", start=0, end=4)
    b = dict(text=a["text"], start=10, end=14)
    first = encoder.encode_records([a, b, a])
    assert len(backend.received) == 2
    assert np.array_equal(first[0, 0], first[0, 2])
    encoder.encode_records([b])
    assert backend.forward_passes == 1
    encoder.encode_records([b], role="document")
    encoder.encode_records([b | {"text": "bank near bank!"}])
    assert backend.forward_passes == 3
    assert encoder.encoded_occurrences == 4
    first[:] = 0
    assert encoder.encode_records([b | {"text": "bank near bank!"}]).sum() > 0


def test_readout_space_commits_context_budget_and_attention_contract():
    one = TargetReadoutEncoder(RecordBackend(max_tokens=512))
    two = TargetReadoutEncoder(RecordBackend(max_tokens=1024))
    assert one.space.space_id != two.space.space_id
    assert one.space.space_id != one.contract.space.space_id
    assert one.access.suffix_access is True
    assert ContextAccess("causal", 512, "native").suffix_access is False
    assert ContextAccess("opaque", 512, "final-token").suffix_access is None
    one.backend.max_tokens = 128
    with pytest.raises(ValueError, match="budget changed"):
        one.encode_records([])


def test_readout_rejects_mismatched_pooling_and_attention():
    with pytest.raises(ValueError, match="final active token"):
        TargetReadoutEncoder(RecordBackend(pooling="first"))
    with pytest.raises(ValueError, match="contradicts"):
        TargetReadoutEncoder(RecordBackend(), attention_direction="bidirectional")
    with pytest.raises(ValueError, match="causal first-position"):
        TargetReadoutEncoder(RecordBackend(pooling="cls"), mode="marked-context")
    backend = RecordBackend()
    backend.contract = replace(backend.contract, representation="marked-target")
    with pytest.raises(ValueError, match="another input carrier"):
        TargetReadoutEncoder(backend)


def test_eos_is_existing_token_and_budget_failure_does_not_cache_partial_results():
    backend = RecordBackend(max_tokens=10)
    encoder = TargetReadoutEncoder(backend, mode="eos")
    row = dict(text="a bank", start=2, end=6)
    with pytest.raises(ValueError, match="token budget"):
        encoder.encode_records([row])
    assert encoder.cache == {} and encoder.encoded_occurrences == 0
    backend.tokenizer.eos_token = None
    with pytest.raises(ValueError, match="no EOS"):
        encoder.encode_records([row])


def test_readout_never_claims_target_conditioning_for_whole_message():
    whole = TargetReadoutEncoder(RecordBackend(), mode="whole-message")
    native = TargetReadoutEncoder(
        RecordBackend(causal=False, pooling="mean"), mode="native"
    )
    assert not whole.capabilities()["target_conditioned"]
    assert not whole.capabilities()["late_chunking"]
    assert native.capabilities()["late_chunking"]
    assert TargetReadoutEncoder(RecordBackend()).capabilities()[
        "per_occurrence_inference"
    ]


@pytest.mark.parametrize("start,end", [(-1, 2), (1, 1), (0, 100), (1.5, 2)])
def test_readout_rejects_invalid_original_offsets(start, end):
    with pytest.raises(ValueError):
        carrier(dict(text="bank", start=start, end=end), "marked-context")


def test_visibility_fixture_targets_actual_occurrence_not_substring_in_clue():
    from experiments.semantic.cycle5_visibility import fixtures

    rows, definitions = fixtures()
    assert len({r["expression"] for r in rows}) == 20
    assert len({r["id"] for r in rows + definitions}) == len(rows + definitions)
    for row in rows:
        assert row["text"][row["start"] : row["end"]] == row["expression"]
        if row["kind"] == "prefix":
            assert (
                row["start"]
                == row["text"].index("The " + row["expression"] + " is mentioned") + 4
            )
    for expression in {r["expression"] for r in rows}:
        switched = [
            r for r in rows if r["expression"] == expression and r["kind"] == "switch"
        ]
        assert switched[0]["text"] == switched[1]["text"]
        assert switched[0]["start"] != switched[1]["start"]


def test_source_conflict_quarantine_rejects_all_versions_not_last_label_wins():
    from experiments.semantic.cycle5_corpus import quarantine_source_conflicts

    row = dict(
        id="source:x",
        context_id="source:c",
        document="source:d",
        text="bank",
        start=0,
        end=4,
        expression="bank",
        senses=["a"],
    )
    safe = row | dict(id="source:y", context_id="source:other")
    kept, audit = quarantine_source_conflicts([row, row | {"senses": ["b"]}, safe])
    assert kept == [safe] and audit["excluded_mentions"] == 2
    kept, audit = quarantine_source_conflicts(
        [row, row | {"id": "source:z", "text": "loan"}, safe]
    )
    assert kept == [safe] and audit["conflicting_context_ids"] == ["source:c"]


def test_fresh_corpus_selection_does_not_read_final_labels(tmp_path):
    from experiments.semantic.cycle5_corpus import load

    row = dict(
        id="source:x",
        context_id="source:c",
        document="source:d",
        text="bank",
        split="evaluation",
    )
    (tmp_path / "rows.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "inventory.json").write_text("[]")
    (tmp_path / "sealed-final-labels.json").write_text("malformed sealed labels")
    assert load(tmp_path)[0] == [row]
    with pytest.raises(ValueError, match="locks"):
        load(tmp_path, final=True)
    for name in ("selection-lock.json", "calibration-lock.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "sealed-final-labels.json").write_text(
        json.dumps({"wrong-source:x": {"target": "a"}})
    )
    with pytest.raises(ValueError, match="exactly cover"):
        load(tmp_path, final=True)


def test_selection_macro_balances_senses_within_ambiguous_expressions():
    import numpy as np

    from experiments.semantic.cycle5_extract import macro

    inventory = [dict(id=str(i), aliases=["a" if i < 2 else "b"]) for i in range(5)]
    rows = [dict(expression="a" if i < 2 else "b", senses=[str(i)]) for i in range(5)]
    prototypes = np.eye(5)
    queries = prototypes[[0, 1, 2, 2, 2]]
    value = macro(queries, prototypes, rows, inventory, {"a": [0, 1], "b": [2, 3, 4]})
    assert abs(value - (1 + 1 / 3) / 2) < 1e-12


def test_natural_tracker_uses_packet_posterior_and_retires_correction():
    from experiments.semantic.cycle5_dialogue import Parser, Tracker

    parser = Parser(
        {
            "entries": [
                dict(surface=v, slot="hotel-area", value=v) for v in ["north", "south"]
            ]
        }
    )
    calibration = dict(calibration_id="cal", smoothed_event_precision=0.9)
    tracker = Tracker("dialogue", parser, calibration)
    turns = [
        dict(id=str(i), turn_id=str(i), text=text)
        for i, text in enumerate(["hotel in the north", "actually the south"])
    ]
    tracker.update(turns[0])
    old = set(tracker.ledger.packets)
    tracker.update(turns[1])
    assert tracker.state == {"hotel-area": "south"}
    assert old <= tracker.ledger.retired
    rebuilt = Tracker("dialogue", parser, calibration)
    for turn in turns:
        rebuilt.update(turn)
    assert rebuilt.state == tracker.state
    assert tracker.max_drift == 0
    uncertain = Tracker(
        "uncertain", parser, calibration | dict(smoothed_event_precision=0.001)
    )
    uncertain.update(turns[0])
    assert uncertain.state == {}
    restored = Tracker.restore(
        parser, calibration, json.loads(json.dumps(tracker.snapshot()))
    )
    assert restored.state == tracker.state
    before = json.loads(json.dumps(restored.snapshot()))
    assert restored.update(turns[0]) == []
    assert restored.snapshot() == before
    with pytest.raises(ValueError, match="Out-of-order"):
        restored.update(dict(id="late", turn_id="0", text="hotel in the north"))
    assert restored.snapshot() == before


def test_multi_gold_probability_mass_and_conservative_zero_error_bound():
    import numpy as np

    from experiments.semantic.cycle5_calibrate import proper
    from experiments.semantic.cycle5_metrics import ratio_interval

    inventory = [dict(id="a"), dict(id="b")]
    rows = [dict(target="a", targets=["a", "b"])]
    value = proper(np.zeros((1, 2)), rows, inventory, [[0, 1]], np.array([0.2]), 1.0)
    assert abs(value["set_valued_nll"] + np.log(0.8)) < 1e-12
    assert abs(value["brier_uniform_acceptable_labels"] - 0.06) < 1e-12
    groups = [dict(document=str(i // 2), expression=str(i % 5)) for i in range(20)]
    interval = ratio_interval(np.zeros(20), np.ones(20), groups, repetitions=100)
    assert interval["value"] == 0
    assert interval["conservative_envelope"][1] > 0.1


def test_paired_macro_zero_difference_has_degenerate_interval():
    import numpy as np

    from experiments.semantic.cycle5_metrics import paired

    rows = [
        dict(document=str(i // 2), expression=str(i % 5), target=str(i % 2))
        for i in range(40)
    ]
    value = np.linspace(0, 1, 40)
    result = paired(value, value, rows, metric="macro", family=3, repetitions=100)
    assert result["estimate"] == 0
    assert all(v["adjusted"] == [0.0, 0.0] for v in result["groups"].values())


def test_sparse_ratio_reports_remain_serializable_and_inadequate():
    import json

    import numpy as np

    from experiments.semantic.cycle5_metrics import ratio_interval

    rows = [dict(document=str(i), expression=str(i)) for i in range(10)]
    for accepted in (0, 1, 10):
        denominator = np.arange(10) < accepted
        report = ratio_interval(np.zeros(10), denominator, rows, repetitions=100)
        restored = json.loads(json.dumps(report, allow_nan=False))
        assert restored == report
        assert all(g["adequate"] is False for g in restored["groups"].values())


def test_resource_measurement_retries_are_bounded(monkeypatch, tmp_path):
    import subprocess

    from experiments.semantic import cycle5_resources as resources

    attempts = []

    def transient(*args, **kwargs):
        attempts.append(kwargs["timeout"])
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, args[0])
        return "8192 cache\n"

    monkeypatch.setattr(resources.subprocess, "check_output", transient)
    assert resources.artifact_bytes(tmp_path) == (8192, 2)
    assert attempts == [0.5, 0.5]
    attempts.clear()

    def unavailable(*args, **kwargs):
        attempts.append(kwargs["timeout"])
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(resources.subprocess, "check_output", unavailable)
    with pytest.raises(subprocess.CalledProcessError):
        resources.artifact_bytes(tmp_path)
    assert attempts == [0.5, 0.5, 0.5]


def test_resource_monitor_stops_inference_if_measurement_fails(monkeypatch, tmp_path):
    import json
    import signal

    from experiments.semantic import cycle5_resources as resources

    entries = [
        dict(pid=101, module="experiments.semantic.cycle5_extract", model=0, rss_kib=1),
        dict(pid=102, module="experiments.semantic.cycle5_fit", model=None, rss_kib=1),
    ]
    monkeypatch.setattr(resources, "processes", lambda: entries)
    monkeypatch.setattr(
        resources,
        "artifact_bytes",
        lambda _: (_ for _ in ()).throw(OSError("du failed")),
    )
    stopped = []
    monkeypatch.setattr(resources.os, "kill", lambda *args: stopped.append(args))
    with pytest.raises(OSError, match="du failed"):
        resources.run(tmp_path)
    assert stopped == [(101, signal.SIGTERM)]
    receipt = json.loads((tmp_path / "deadline-enforcement.json").read_text())
    assert receipt["stops"][0]["reason"] == "resource measurement unavailable"
