import json

import pytest

from perception.contracts import UNKNOWN
from perception.evidence import EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.journal import JournaledEvidenceLedger
from perception.memory import WorkingMemory


def packet(index, retracts=()):
    return EvidencePacket(
        "span:" + str(index % 4),
        [str(index)],
        "speaker",
        str(index),
        {"a": 2.0, "b": 0.5, UNKNOWN: 1.0},
        "cal",
        "speaker",
        kind="snapshot",
        retracts=list(retracts),
    )


def probabilities(memory):
    return {
        s: [(h.candidate_concept_id, h.probability, h.status) for h in hs]
        for s, hs in memory.hypotheses.items()
    }


def test_journal_bounded_replay_retraction_restart_and_tombstones(tmp_path):
    path = tmp_path / "journal.sqlite3"
    journal = JournaledEvidenceLedger(path, ["cal"], 17)
    reference = IndexedEvidenceLedger(WorkingMemory(), ["cal"])
    first = packet(0)
    for i in range(120):
        p = packet(i, [first.packet_id] if i == 10 else [])
        assert journal.apply(p, ["a", "b"]) == reference.apply(p, ["a", "b"])
        if i % 31 == 0:
            journal.close()
            journal = JournaledEvidenceLedger(path, ["cal"], 17)
            assert journal.replayed_events < 17
        assert probabilities(journal.memory) == probabilities(reference.memory)
    state = json.loads(json.dumps(journal.memory.snapshot()))
    assert journal.apply(first, ["a", "b"])["replay"]
    assert journal.memory.snapshot() == state
    journal.close()


def test_journal_recovers_durable_event_after_publication_crash(tmp_path, monkeypatch):
    path = tmp_path / "journal.sqlite3"
    journal = JournaledEvidenceLedger(path, ["cal"])
    with monkeypatch.context() as patch:

        def crash(*args, **kwargs):
            raise RuntimeError("simulated crash after durable intent")

        patch.setattr(IndexedEvidenceLedger, "_publish", crash)
        with pytest.raises(RuntimeError):
            journal.apply(packet(1), ["a", "b"])
    assert not journal.packets
    with pytest.raises(ValueError, match="Reopen"):
        journal.checkpoint()
    with pytest.raises(ValueError, match="Reopen"):
        journal.apply(packet(2), ["a", "b"])
    journal.close()
    restored = JournaledEvidenceLedger(path, ["cal"])
    assert packet(1).packet_id in restored.packets
    assert restored.replayed_events == 1
    restored.close()


def test_stale_writer_rejected_before_memory_publication(tmp_path):
    path = tmp_path / "journal.sqlite3"
    a = JournaledEvidenceLedger(path, ["cal"])
    b = JournaledEvidenceLedger(path, ["cal"])
    a.apply(packet(1), ["a", "b"])
    with pytest.raises(ValueError, match="Stale"):
        b.apply(packet(2), ["a", "b"])
    assert not b.packets
    a.close()
    b.close()


def test_corrupt_checkpoint_fails_closed(tmp_path):
    path = tmp_path / "journal.sqlite3"
    journal = JournaledEvidenceLedger(path, ["cal"])
    journal.apply(packet(1), ["a", "b"])
    journal.checkpoint()
    with journal.connection:
        journal.connection.execute("UPDATE checkpoint SET state_hash='corrupt'")
    journal.close()
    with pytest.raises(ValueError, match="Corrupt"):
        JournaledEvidenceLedger(path, ["cal"])
