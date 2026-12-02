import asyncio
import json
import math

import numpy as np
import pytest

from perception.anytime import AnytimePolicy, StageEstimate
from perception.candidate import CandidateScore
from perception.candidate_calibration import CandidateCalibration
from perception.context import ConservativeExtractor
from perception.contracts import UNKNOWN, Concept, Message
from perception.memory import ConceptMemory
from perception.observations import ObservationExtractor
from perception.pipeline import PerceptionPipeline
from perception.scheduling import Budget


def calibration():
    return CandidateCalibration(
        "fixture",
        "development-digest",
        dict(
            mean=[0.0] * 8, scale=[1.0] * 8, weights=[math.log(0.1 / 0.9)] + [0.0] * 8
        ),
        1.0,
        0.2,
        0.8,
        0.8,
    )


class Scorer:
    scorer_id = "fixture"

    def score_batch(self, requests):
        return [
            CandidateScore(
                r.observation_id,
                r.candidate.concept_id,
                self.scorer_id,
                r.input_hash,
                5.0 if r.candidate.concept_id == "water" else 0.0,
            )
            for r in requests
        ]


class InlineRunner:
    async def call(self, component, method, args, budget):
        budget.reserve()
        return getattr(component, method)(*args)

    def close(self):
        pass


def pipeline(**kwargs):
    return PerceptionPipeline(
        ConservativeExtractor(["bank"]),
        ConceptMemory(
            [
                Concept("water", ["bank"], ["land near water"]),
                Concept("finance", ["bank"], ["financial institution"]),
            ]
        ),
        candidate_scorer=Scorer(),
        candidate_calibration=calibration(),
        packet_mode=True,
        ledger_kind="indexed",
        calibration_confidence=1.0,
        max_spans=1,
        runner=InlineRunner(),
        **kwargs
    )


def test_candidate_pipeline_snapshot_replay_restart_and_source_offsets():
    async def run():
        p = pipeline()
        old = Message("old", "channel", "source", "t0", "Rain.", "c")
        message = Message("new", "channel", "source", "t1", "bank", "c")
        updates = [u async for u in p.perceive(message, [old], Budget(5, 4))]
        scored = next(u for u in updates if u.stage == "candidate_scored")
        span_id = scored.spans[0]["span_id"]
        posterior = scored.diagnostics["decisions"][span_id]["posterior"]
        before = {
            h.candidate_concept_id: h.probability for h in p.memory.hypotheses[span_id]
        }
        assert before == pytest.approx(posterior)
        count = len(p.packet_ledger.packets)
        [u async for u in p.perceive(message, [old], Budget(5, 4))]
        assert len(p.packet_ledger.packets) == count
        restored = pipeline()
        restored.restore(p.snapshot())
        assert {
            h.candidate_concept_id: h.probability
            for h in restored.memory.hypotheses[span_id]
        } == pytest.approx(before)
        changed = pipeline()
        changed.candidate_calibration = CandidateCalibration(
            "fixture", "different", calibration().fit, 1.0, 0.2
        )
        with pytest.raises(ValueError):
            changed.restore(p.snapshot())

    asyncio.run(run())


def test_calibration_rejects_partial_or_wrong_model_scores():
    cal = calibration()
    with pytest.raises(ValueError):
        cal.convert([CandidateScore("o", "a", "fixture", "h", None, truncated=True)])
    with pytest.raises(ValueError):
        cal.convert([CandidateScore("o", "a", "other", "h", 1.0)])
    posterior, ratio, _ = cal.convert(
        [
            CandidateScore("o", "a", "fixture", "h", 1.0),
            CandidateScore("o", "b", "fixture", "h2", 0.0),
        ]
    )
    prior = dict(a=0.4, b=0.4, **{UNKNOWN: 0.2})
    restored = {c: prior[c] * ratio[c] for c in prior}
    assert restored == pytest.approx(posterior)


def test_anytime_selects_supported_gain_without_forcing_commitment():
    estimates = dict(
        slow=StageEstimate(0.1, 2.0, 50, "dev"),
        fast=StageEstimate(0.08, 0.1, 50, "dev"),
    )
    assert AnytimePolicy(estimates).select(["slow", "fast"], 3, 1) == ["fast"]
    assert AnytimePolicy(estimates, mode="fixed").select(["slow", "fast"], 3, 1) == [
        "slow"
    ]
    assert AnytimePolicy(estimates).select(["slow", "fast"], 0.01, 4) == []
    with pytest.raises(ValueError):
        StageEstimate(0.1, 0.1, 50, "final", "final")

    async def run():
        p = pipeline(
            anytime_policy=AnytimePolicy(
                {"candidate": StageEstimate(0.1, 1, 20, "dev")}
            )
        )
        updates = [
            u
            async for u in p.perceive(
                Message("x", "channel", "s", "t", "bank", "c"), [], Budget(0.1, 1)
            )
        ]
        assert updates[-1].diagnostics["selected_stages"] == []
        assert all(
            h["status"] != "PROVISIONALLY_GROUNDED" for h in updates[-1].hypotheses
        )

    asyncio.run(run())


def test_observation_alternatives_remain_attributed_and_unresolved():
    extractor = ObservationExtractor(ConservativeExtractor(["bank", "river"]))
    message = Message(
        "x", "channel", "s", "t", "The bank by the river. It moved, actually bank.", "c"
    )
    spans, relations = extractor.extract(message)
    references = [s for s in spans if s.span_type == "REFERENCE"]
    assert (
        references and references[0].provenance["reference_resolution"] == "unresolved"
    )
    assert len(references[0].provenance["referent_alternatives"]) == 2
    assert {r.predicate for r in relations} >= {
        "possible-coreference",
        "possible-correction",
    }
    assert all(
        r.qualifiers["source_id"] == "s" and r.qualifiers["scope"] == "unresolved"
        for r in relations
    )


def test_corpus_offsets_and_partition_prefixed_dialogue_identity():
    from experiments.semantic.cycle6_aux_corpus import pack_dialogue
    from experiments.semantic.cycle6_corpus import attribution, marked_text

    text, spans = marked_text("🌿 <WSD>bank</WSD> and <WSD>bank</WSD>")
    assert [text[a:b] for a, b in spans] == ["bank", "bank"]
    assert attribution("author=A;title=B;page=12") == attribution(
        "author=A;title=B;page=47"
    )
    raw = dict(
        dialogue_id="1_00000", turns=[dict(utterance="x", speaker="USER", frames=[])]
    )
    assert pack_dialogue(raw, "train")[0]["id"] != pack_dialogue(raw, "test")[0]["id"]


def test_multigold_calibration_counts_mass_and_missing_encodings():
    from experiments.semantic.cycle6_alignment import ranks_global
    from experiments.semantic.cycle6_primary import posterior

    rank = dict(
        features=np.zeros((1, 10)),
        raw=[np.array([math.log(3), 0.0])],
        candidates=[["b", "a"]],
    )
    fit = dict(
        mean=[0.0] * 10, scale=[1.0] * 10, weights=[math.log(0.1 / 0.9)] + [0.0] * 10
    )
    result = posterior(rank, [dict(targets=["a", "b"])], fit, 1.0)
    assert result["metrics"]["set_valued_nll"] == pytest.approx(-math.log(0.9))
    assert result["metrics"]["brier_uniform_gold"] == pytest.approx(0.11625)
    rows = [dict(targets=["a", "b"]), dict(targets=["a"])]
    scored = ranks_global(
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.eye(2),
        rows,
        [dict(id="a"), dict(id="b")],
        np.array([True, False]),
        np.ones(2, bool),
    )
    assert scored["mrr"].tolist() == [1.0, 0.0]


def test_persistent_worker_uses_candidate_fitted_prior(tmp_path, monkeypatch):
    from perception import worker
    from perception.storage import SQLiteStore

    p = pipeline()
    p.candidate_calibration = CandidateCalibration(
        "fixture", "dev", calibration().fit, 1.0, 0.35
    )
    p.memory.unknown_prior = 0.35
    monkeypatch.setattr(worker, "build_pipeline", lambda config: p)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(dict(schema_version=1, database="state.sqlite3", max_operations=4))
    )
    store = SQLiteStore(tmp_path / "state.sqlite3")
    message = Message("worker", "channel", "s", "t", "bank", "conversation")
    store.enqueue(message)
    asyncio.run(worker.run_worker(config, once=True))
    state = store.load_state("conversation")
    assert state["memory"]["unknown_prior"] == 0.35
    probability = next(
        h["probability"]
        for hs in state["memory"]["hypotheses"].values()
        for h in hs
        if h["candidate_concept_id"] == UNKNOWN
    )
    assert probability == pytest.approx(0.1)
    store.close()


def test_inference_reserves_final_ten_minutes_without_reset(tmp_path, monkeypatch):
    from experiments.semantic import cycle6_resources

    (tmp_path / "primary-tier.json").write_text(json.dumps(dict(deadline_epoch=1000)))
    lease = tmp_path / "lease.json"
    lease.write_text(json.dumps(dict(epoch=700, healthy=True)))
    monkeypatch.setenv("CYCLE6_RESOURCE_LEASE", str(lease))
    monkeypatch.setattr(cycle6_resources.time, "time", lambda: 700)
    with pytest.raises(TimeoutError):
        cycle6_resources.check_lease(tmp_path)
    assert cycle6_resources.check_lease(tmp_path, verification=True)[0] == 1000
    monkeypatch.setattr(cycle6_resources.time, "time", lambda: 1001)
    with pytest.raises(TimeoutError):
        cycle6_resources.check_lease(tmp_path, verification=True)


def test_candidate_and_retrieval_share_one_replacing_snapshot():
    class RetrievalCalibration:
        calibration_id = "retrieval-fixture"
        candidate_policy = "alias-gated-v1"
        feature_schema = "legacy-v1"
        domain = "fixture"
        unknown_prior = 0.2

        def supports(self, *args):
            return True

        def likelihoods(self, candidates):
            return {c: 20.0 if c == "finance" else 1.0 for c in candidates}

    async def run():
        p = pipeline(calibrator=RetrievalCalibration())
        updates = [
            u
            async for u in p.perceive(
                Message("mix", "ch", "s", "t", "bank", "c"), [], Budget(5, 4)
            )
        ]
        scored = next(u for u in updates if u.stage == "candidate_scored")
        span_id = scored.spans[0]["span_id"]
        expected = scored.diagnostics["decisions"][span_id]["posterior"]
        actual = {
            h.candidate_concept_id: h.probability for h in p.memory.hypotheses[span_id]
        }
        assert actual == pytest.approx(expected)
        assert len(p.packet_ledger.retired) == 1
        active = [e for e in p.memory.evidence.values() if e.active]
        assert (
            len(active) == 1
            and active[0].calibration_id == p.candidate_calibration.calibration_id
        )

    asyncio.run(run())


def test_natural_pln_retrieval_miss_is_not_correct_unknown():
    import numpy as np

    from experiments.semantic.cycle6_pln_quality import (
        binding_targets,
        correct_binding,
        predictions,
    )

    known, targets = binding_targets(
        {"value": "Paris"},
        [{"slot": "hotel.city", "value": "paris"}],
        {"flight.destination": ["Paris"]},
        {"hotel.city": {"paris"}, "flight.destination": {"paris"}},
    )
    case = dict(known=known, targets=targets)
    assert known and targets == []
    assert not correct_binding(-1, case)
    assert not correct_binding(0, case)
    fit = dict(
        candidate_fit=dict(mean=[0.0], scale=[1.0], weights=[0.0, 0.0]),
        unknown_fit=dict(
            mean=[0.0] * 3, scale=[1.0] * 3, weights=[20.0, 0.0, 0.0, 0.0]
        ),
    )
    for matrix in (np.empty((0, 1)), np.array([[0.5]])):
        predicted, _, _, nll = predictions([case], [matrix], fit)
        assert predicted.tolist() == [-1]
        assert nll[0] == pytest.approx(-np.log(1e-12))
    absent, absent_targets = binding_targets(
        {"value": "Paris"}, [], {"flight.destination": ["Paris"]}, {}
    )
    assert not absent and absent_targets == []
    assert correct_binding(-1, dict(known=absent, targets=absent_targets))
