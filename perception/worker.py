"""One persistent local worker; model processes survive between incoming messages."""

from __future__ import annotations

import asyncio
import json
import os

from .calibration import Calibrator
from .context import ConservativeExtractor, SpacyExtractor
from .contracts import SemanticSpace
from .encoders import MarkedTargetEncoder, TransformerEncoder
from .integration import config_path, load_config
from .memory import ConceptMemory, UnknownBuffer, WorkingMemory
from .pipeline import PerceptionPipeline
from .scheduling import Budget
from .storage import SQLiteStore


def build_pipeline(config):
    concept_path = config_path(config, "concepts")
    concepts = (
        ConceptMemory.from_records(json.loads(concept_path.read_text(encoding="utf-8")))
        if concept_path
        else ConceptMemory()
    )
    extraction = config.get("extractor", {"kind": "conservative"})
    if extraction["kind"] == "conservative":
        extractor = ConservativeExtractor(
            [a for c in concepts.concepts.values() for a in c.aliases]
        )
    elif extraction["kind"] == "spacy":
        # Load the optional parser in its child process rather than at ingestion.
        extractor = LazySpacyExtractor(extraction.get("model", "en_core_web_sm"))
    else:
        raise ValueError("Unknown extractor kind")
    if extraction.get("observations", False):
        from .observations import ObservationExtractor

        extractor = ObservationExtractor(extractor)
    encoders = []
    for item in config.get("encoders", []):
        item = dict(item)
        kind = item.pop("kind")
        if kind == "transformer":
            encoders.append(TransformerEncoder(**item))
        elif kind == "marked-target":
            key_env = item.pop("api_key_env", None)
            if key_env:
                item["api_key"] = os.getenv(key_env, "")
            encoders.append(MarkedTargetEncoder(**item))
        elif kind == "local-embedding":
            from .representations import LocalEmbeddingEncoder

            encoders.append(LocalEmbeddingEncoder(**item))
        elif kind == "target-readout":
            from .readout import TargetReadoutEncoder
            from .representations import LocalEmbeddingEncoder

            backend = LocalEmbeddingEncoder(**item.pop("backend"))
            encoders.append(TargetReadoutEncoder(backend, **item))
        else:
            raise ValueError("Unknown encoder kind: " + kind)
    calibration_path = config_path(config, "calibration")
    calibrator = (
        Calibrator(**json.loads(calibration_path.read_text()))
        if calibration_path
        else None
    )
    from .alignment import TransformationRegistry

    registry_path = config_path(
        config, "transformation_registry", ".semantic/transformations"
    )
    registry = TransformationRegistry(registry_path)
    transformations = [
        registry.get(identifier) for identifier in config.get("transformations", [])
    ]
    reasoner = None
    if config.get("pln_bridge"):
        from .pln import CommandPLNReasoner

        reasoner = CommandPLNReasoner(**config["pln_bridge"])
    candidate_scorer, candidate_calibration, anytime_policy = None, None, None
    if config.get("candidate_scorer"):
        from .candidate import LocalCandidateScorer
        from .candidate_calibration import CandidateCalibration

        item = dict(config["candidate_scorer"])
        if item.pop("kind") != "local-sequence-classifier":
            raise ValueError("Unsupported configured candidate backend")
        candidate_scorer = LocalCandidateScorer(**item)
        path = config_path(config, "candidate_calibration")
        if path is None:
            raise ValueError("Candidate scoring requires a fitted calibration file")
        candidate_calibration = CandidateCalibration(**json.loads(path.read_text()))
    if config.get("anytime_policy"):
        from .anytime import AnytimePolicy

        anytime_policy = AnytimePolicy(**config["anytime_policy"])
    return PerceptionPipeline(
        extractor,
        concepts,
        encoders,
        calibrator,
        transformations,
        reasoner=reasoner,
        context_chars=config.get("context_chars", 6000),
        context_messages=config.get("context_messages", 8),
        max_spans=config.get("max_spans", 64),
        calibration_confidence=config.get("calibration_confidence", 0.0),
        packet_mode=config.get("packet_mode", False),
        ledger_kind=config.get("ledger_kind", "reference"),
        reasoner_snapshot_owner=config.get("reasoner_snapshot_owner"),
        candidate_scorer=candidate_scorer,
        candidate_calibration=candidate_calibration,
        candidate_limit=config.get("candidate_limit", 10),
        anytime_policy=anytime_policy,
        semantic_spaces=[
            SemanticSpace(**space) for space in config.get("semantic_spaces", [])
        ],
    )


class LazySpacyExtractor:
    def __init__(self, model):
        self.model, self.extractor = model, None

    def extract(self, message):
        if self.extractor is None:
            self.extractor = SpacyExtractor(self.model)
        return self.extractor.extract(message)


async def run_worker(config_file, once=False):
    import fcntl

    config = load_config(config_file)
    if config.get("atomspace"):
        from .atom_worker import run_atom_worker

        return await run_atom_worker(config, once)
    database = config_path(config, "database", ".semantic/state.sqlite3")
    database.parent.mkdir(parents=True, exist_ok=True)
    # SQLite serializes ingress; this lock additionally serializes memory revisions across workers.
    lock = open(str(database) + ".worker.lock", "a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("Another perception worker owns this database")
    store, pipeline = SQLiteStore(database), build_pipeline(config)
    seconds = float(config.get("budget_seconds", 30))
    try:
        while True:
            claimed = store.claim(lease_seconds=seconds + 15)
            if claimed is None:
                if once:
                    return
                await asyncio.sleep(0.2)
                continue
            message, token = claimed
            # Reset per-conversation state even when no snapshot exists.
            pipeline.memory = WorkingMemory(
                unknown_prior=(
                    pipeline.calibrator.unknown_prior
                    if pipeline.calibrator
                    else (
                        pipeline.candidate_calibration.unknown_prior
                        if pipeline.candidate_calibration
                        else 0.2
                    )
                )
            )
            pipeline.spans, pipeline.embeddings = {}, {}
            pipeline.unknowns = UnknownBuffer()
            pipeline.restore(store.load_state(message.conversation_id))
            try:
                budget = Budget(seconds, int(config.get("max_operations", 5)))
                async for update in pipeline.perceive(
                    message, store.recent(message), budget
                ):
                    store.save_update(message, update, pipeline.snapshot())
                store.finish(message.message_id, token)
            except Exception as error:
                store.finish(
                    message.message_id, token, type(error).__name__ + ": " + str(error)
                )
            if once:
                return
    finally:
        pipeline.close()
        store.close()
        lock.close()
