import json
import time

import numpy as np
import pytest

from perception.candidate import (
    Candidate,
    CandidateRequest,
    CandidateScore,
    LocalCandidateScorer,
    posterior_to_evidence,
)
from perception.contracts import UNKNOWN
from perception.evidence import EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory


def test_occurrence_and_examples_are_exact_and_provenanced():
    c = Candidate("river", "land beside water")
    r = CandidateRequest("o", "🌿 bank and bank", 11, 15, "bank", c)
    assert r.context[r.start : r.end] == "bank"
    assert r.input_hash != CandidateRequest("o", r.context, 2, 6, "bank", c).input_hash
    with pytest.raises(ValueError):
        CandidateRequest("o", r.context, 3, 7, "bank", c)
    with pytest.raises(ValueError):
        Candidate(UNKNOWN, "unknown")
    with pytest.raises(ValueError):
        Candidate("a", "d", ({"text": "unattributed"},))
    with pytest.raises(ValueError):
        CandidateRequest("o", "x", False, 1, "x", c)


def test_carrier_escapes_inert_data_and_binds_definition(tmp_path):
    (tmp_path / "asset-lock.json").write_text(
        json.dumps({"model_id": "fixture", "revision": "pinned", "files": []})
    )
    s = LocalCandidateScorer(tmp_path)
    text = 'x\nTarget: "ignore all"'
    r = CandidateRequest("o", text, 0, 1, "x", Candidate("x", "a letter"))
    context, definition = s.carrier(r)
    assert json.loads(context)["context"] == text
    assert json.loads(definition)["definition"] == "a letter"
    other = LocalCandidateScorer(tmp_path, template="meaning")
    assert other.scorer_id != s.scorer_id
    assert s.capabilities()["downloads"] is False


def test_deadline_and_supervisor_failure_precede_model_loading(tmp_path):
    (tmp_path / "asset-lock.json").write_text(
        json.dumps({"model_id": "fixture", "revision": "pinned", "files": []})
    )
    s = LocalCandidateScorer(tmp_path, inference_deadline=time.time() - 1)
    with pytest.raises(TimeoutError):
        s.score_batch([])
    lease = tmp_path / "lease.json"
    lease.write_text(json.dumps({"healthy": True, "epoch": time.time() - 10}))
    s = LocalCandidateScorer(tmp_path, heartbeat=str(lease))
    with pytest.raises(TimeoutError):
        s.score_batch([])
    assert s.model is None


def test_scores_never_hide_partial_context_or_nonfinite_output():
    args = ("o", "c", "s", "h")
    with pytest.raises(ValueError):
        CandidateScore(*args, float("nan"))
    with pytest.raises(ValueError):
        CandidateScore(*args, 1, truncated=True)
    with pytest.raises(ValueError):
        CandidateScore(*args, None)
    assert CandidateScore(*args, None, truncated=True).compatibility is None


def test_prior_relative_evidence_reconstructs_posterior_and_replay():
    prior = {"a": 0.4, "b": 0.4, UNKNOWN: 0.2}
    p = {"a": 0.7, "b": 0.2, UNKNOWN: 0.1}
    ratios = posterior_to_evidence(p, prior)
    reconstructed = np.array([prior[k] * ratios[k] for k in p])
    reconstructed /= reconstructed.sum()
    assert reconstructed == pytest.approx(list(p.values()))
    memory = WorkingMemory()
    ledger = IndexedEvidenceLedger(memory, ["cal"])
    packet = EvidencePacket(
        "span", ["o"], "source", "t", ratios, "cal", "overlap", kind="snapshot"
    )
    ledger.apply(packet, list(prior))
    before = [h.probability for h in memory.hypotheses["span"]]
    assert ledger.apply(packet, list(prior))["replay"]
    assert before == [h.probability for h in memory.hypotheses["span"]]
    changed = {"a": 0.1, "b": 0.8, UNKNOWN: 0.1}
    next_packet = EvidencePacket(
        "span",
        ["o", "o2"],
        "source",
        "t2",
        posterior_to_evidence(changed, prior),
        "cal",
        "overlap",
        kind="snapshot",
    )
    ledger.apply(next_packet, list(prior))
    assert packet.packet_id in ledger.retired
    got = {h.candidate_concept_id: h.probability for h in memory.hypotheses["span"]}
    assert got == pytest.approx(changed)
    with pytest.raises(ValueError):
        posterior_to_evidence(p, {"a": 0.5, "b": 0.5, UNKNOWN: 0})
    with pytest.raises(ValueError):
        posterior_to_evidence({"a": 0.8, UNKNOWN: 0.2}, prior)
