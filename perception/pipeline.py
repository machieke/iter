"""Incremental perception with explicit uncertainty and optional refinement backends."""

from __future__ import annotations

import asyncio

from .calibration import relative_features
from .context import assemble_context
from .contracts import (
    UNKNOWN,
    ContextualEmbedding,
    Evidence,
    PerceptionUpdate,
    SemanticSpace,
    SemanticSpan,
    digest,
    record,
)
from .memory import UnknownBuffer, WorkingMemory
from .scheduling import BudgetExhausted, ProcessRunner


class PerceptionPipeline:
    def __init__(
        self,
        extractor,
        concepts,
        encoders=(),
        calibrator=None,
        transformations=(),
        reasoner=None,
        context_chars=6000,
        context_messages=8,
        max_spans=64,
        runner=None,
        calibration_confidence=0.0,
        semantic_spaces=(),
        packet_mode=False,
        ledger_kind="reference",
        reasoner_snapshot_owner=None,
        candidate_scorer=None,
        candidate_calibration=None,
        candidate_limit=10,
        anytime_policy=None,
    ):
        self.extractor, self.concepts = extractor, concepts
        self.encoders, self.calibrator, self.reasoner = (
            list(encoders),
            calibrator,
            reasoner,
        )
        self.transformations = list(transformations)
        self.semantic_spaces = {space.space_id: space for space in semantic_spaces}
        self.context_chars, self.context_messages, self.max_spans = (
            context_chars,
            context_messages,
            max_spans,
        )
        if not 0 <= calibration_confidence <= 1:
            raise ValueError("Calibration evidence confidence must be in [0,1]")
        self.calibration_confidence = calibration_confidence
        self.packet_mode = packet_mode
        if ledger_kind not in {"reference", "indexed"}:
            raise ValueError("Unknown packet ledger implementation")
        self.ledger_kind = ledger_kind
        self.reasoner_snapshot_owner = reasoner_snapshot_owner
        self.candidate_scorer, self.candidate_calibration = (
            candidate_scorer,
            candidate_calibration,
        )
        self.candidate_limit, self.anytime_policy = candidate_limit, anytime_policy
        if (candidate_scorer is None) != (candidate_calibration is None):
            raise ValueError(
                "Candidate scoring requires an explicit fitted calibration"
            )
        if (
            candidate_scorer
            and candidate_scorer.scorer_id != candidate_calibration.scorer_id
        ):
            raise ValueError("Candidate scorer/calibration identity mismatch")
        if isinstance(candidate_limit, bool) or candidate_limit not in {2, 5, 10, 20}:
            raise ValueError("Candidate limit must be one of 2/5/10/20")
        if reasoner_snapshot_owner and reasoner is None:
            raise ValueError("An authoritative reasoner owner requires a reasoner")
        if packet_mode and calibrator is None and candidate_calibration is None:
            raise ValueError("Packet mode requires an explicit likelihood calibrator")
        self.runner = runner or ProcessRunner()
        self.memory, self.spans, self.embeddings, self.unknowns = (
            WorkingMemory(
                unknown_prior=(
                    calibrator.unknown_prior
                    if calibrator
                    else (
                        candidate_calibration.unknown_prior
                        if candidate_calibration
                        else 0.2
                    )
                )
            ),
            {},
            {},
            UnknownBuffer(),
        )

    def restore(self, state):
        if state:
            if state.get("candidate_calibration_id") != (
                self.candidate_calibration.calibration_id
                if self.candidate_calibration
                else None
            ):
                raise ValueError(
                    "Stored candidate calibration differs from configuration"
                )
            if state.get("anytime_policy_id") != (
                self.anytime_policy.policy_id if self.anytime_policy else None
            ):
                raise ValueError("Stored anytime policy differs from configuration")
            if state.get("reasoner_snapshot_owner") != self.reasoner_snapshot_owner:
                raise ValueError(
                    "Stored authoritative reasoner owner differs from configuration"
                )
            self.memory = WorkingMemory.restore(state["memory"])
            if (
                self.candidate_calibration
                and not self.calibrator
                and self.memory.unknown_prior
                != self.candidate_calibration.unknown_prior
            ):
                raise ValueError("Stored prior differs from candidate calibration")
            if (
                self.calibrator
                and self.memory.unknown_prior != self.calibrator.unknown_prior
            ):
                raise ValueError("Stored prior differs from the calibration contract")
            self.spans = {s["span_id"]: SemanticSpan(**s) for s in state["spans"]}
            self.embeddings = {}
            for value in state.get("embeddings", []):
                value = dict(value)
                value["space"] = SemanticSpace(**value["space"])
                embedding = ContextualEmbedding(**value)
                self.semantic_spaces[embedding.space.space_id] = embedding.space
                self.embeddings[(embedding.span_id, embedding.space.space_id)] = (
                    embedding
                )
            self.unknowns = UnknownBuffer()
            for observation in state.get("unknowns", []):
                self.unknowns.observations[
                    (observation["observation_id"], observation["space_id"])
                ] = observation

        if self.packet_mode:
            ledger = self._ledger_class()
            self.packet_ledger = (
                ledger.restore(self.memory, state["packet_ledger"])
                if state and state.get("packet_ledger")
                else ledger(self.memory, self._calibration_ids())
            )
            if self.packet_ledger.calibration_ids != self._calibration_ids():
                raise ValueError(
                    "Stored packet calibration differs from worker configuration"
                )

    def snapshot(self):
        state = {
            "schema_version": 1,
            "memory": self.memory.snapshot(),
            "spans": [record(s) for s in self.spans.values()],
            "embeddings": [record(e) for e in self.embeddings.values()],
            "unknowns": list(self.unknowns.observations.values()),
        }
        if self.packet_mode and hasattr(self, "packet_ledger"):
            state["packet_ledger"] = self.packet_ledger.snapshot()
        if self.reasoner_snapshot_owner:
            state["reasoner_snapshot_owner"] = self.reasoner_snapshot_owner
        if self.candidate_calibration:
            state["candidate_calibration_id"] = (
                self.candidate_calibration.calibration_id
            )
        if self.anytime_policy:
            state["anytime_policy_id"] = self.anytime_policy.policy_id
        return state

    def _calibration_ids(self):
        return {
            c.calibration_id
            for c in (self.calibrator, self.candidate_calibration)
            if c is not None
        }

    def _ledger_class(self):
        from .evidence import EvidenceLedger
        from .indexed_ledger import IndexedEvidenceLedger

        return (
            IndexedEvidenceLedger if self.ledger_kind == "indexed" else EvidenceLedger
        )

    def _update(self, message, stage, affected, **diagnostics):
        return PerceptionUpdate(
            message.message_id,
            stage,
            [record(self.spans[s]) for s in affected],
            [record(h) for s in affected for h in self.memory.hypotheses.get(s, [])],
            [
                record(r)
                for r in self.memory.relations.values()
                if r.message_id == message.message_id
                or set(r.dependencies) & set(affected)
            ],
            diagnostics,
        )

    def _activate(self, target, embeddings, context):
        if self.packet_mode and (
            not hasattr(self, "packet_ledger")
            or self.packet_ledger.memory is not self.memory
        ):
            self.packet_ledger = self._ledger_class()(
                self.memory, self._calibration_ids()
            )
        candidates = self.concepts.retrieve(
            target.surface_form,
            embeddings,
            alias_gate=self.calibrator is not None
            and self.calibrator.candidate_policy == "alias-gated-v1",
        )
        if self.calibrator and self.calibrator.feature_schema == "relative-v1":
            candidates = relative_features(candidates)
        transformation_ids = sorted(
            {
                identifier
                for e in embeddings
                for identifier in e.provenance.get("transformation_ids", [])
            }
        )
        if self.calibrator and self.calibrator.supports(
            candidates, [e.space.space_id for e in embeddings], transformation_ids
        ):
            likelihoods = self.calibrator.likelihoods(candidates)
            evidence = Evidence(
                "evidence:"
                + digest(
                    [
                        target.span_id,
                        context.context_id,
                        self.calibrator.calibration_id,
                        likelihoods,
                    ]
                ),
                target.span_id,
                "retrieval",
                likelihoods,
                self.calibration_confidence,
                "perception:" + target.span_id,
                self.calibrator.calibration_id,
                context.provenance.get("observation_ids", context.message_ids),
                {
                    "context_id": context.context_id,
                    "spaces": [e.space.space_id for e in embeddings],
                    "transformation_ids": sorted(
                        {
                            identifier
                            for e in embeddings
                            for identifier in e.provenance.get("transformation_ids", [])
                        }
                    ),
                    "domain": self.calibrator.domain,
                    "method": "joint-log-linear",
                },
            )
            if self.packet_mode:
                from .evidence import EvidencePacket

                packet = EvidencePacket(
                    target.span_id,
                    evidence.observation_ids,
                    target.provenance.get("source_id", "unspecified"),
                    target.provenance.get("timestamp", "unspecified"),
                    likelihoods,
                    evidence.calibration_id,
                    evidence.correlation_group,
                    likelihood_confidence=evidence.confidence,
                    kind="snapshot",
                    scope={"context_id": context.context_id},
                    transformation_path=transformation_ids,
                )
                self.packet_ledger.apply(packet, candidates)
            else:
                self.memory.replace_evidence(evidence, candidates)
        else:
            if self.packet_mode:
                self.packet_ledger.activate(target.span_id, candidates)
            else:
                self.memory.activate(target.span_id, candidates)
        return candidates

    async def _score_candidates(self, eligible, context, embeddings, budget):
        from .candidate import Candidate, CandidateRequest
        from .evidence import EvidencePacket

        requests, groups = [], []
        for target in eligible:
            candidates = self.concepts.retrieve(
                target.surface_form,
                embeddings[target.span_id],
                limit=self.candidate_limit,
                alias_gate=True,
            )
            # Missing definitions are an explicit unavailable candidate set.
            known = sorted(set(candidates) - {UNKNOWN})
            if any(not self.concepts.concepts[c].definitions for c in known):
                continue
            start, end = context.locate(
                target.message_id, target.start_offset, target.end_offset
            )
            part = [
                CandidateRequest(
                    context.context_id + ":" + target.span_id,
                    context.text,
                    start,
                    end,
                    target.surface_form,
                    Candidate(c, "\n".join(self.concepts.concepts[c].definitions)),
                )
                for c in known
            ]
            groups.append((target, candidates, len(requests), len(part)))
            requests.extend(part)
        results = (
            await self.runner.call(
                self.candidate_scorer, "score_batch", (requests,), budget
            )
            if requests
            else []
        )
        if len(results) != len(requests) or any(
            s.input_hash != r.input_hash or s.concept_id != r.candidate.concept_id
            for s, r in zip(results, requests)
        ):
            raise ValueError("Candidate backend returned different inputs or order")
        decisions = {}
        for target, candidates, start, count in groups:
            part = results[start : start + count]
            if any(s.truncated or s.compatibility is None for s in part):
                decisions[target.span_id] = dict(
                    decision="abstain", reason="candidate input over budget"
                )
                continue
            posterior, likelihoods, decision = self.candidate_calibration.convert(part)
            decision["posterior"] = posterior
            decisions[target.span_id] = decision
            packet = EvidencePacket(
                target.span_id,
                context.provenance.get("observation_ids", context.message_ids),
                target.provenance.get("source_id", "unspecified"),
                target.provenance.get("timestamp", "unspecified"),
                likelihoods,
                self.candidate_calibration.calibration_id,
                "perception:" + target.span_id,
                likelihood_confidence=self.calibration_confidence,
                kind="snapshot",
                scope={
                    "context_id": context.context_id,
                    "scorer_id": self.candidate_scorer.scorer_id,
                    "fitted_prior": decision.get("fitted_prior"),
                    "candidate_input_hashes": [s.input_hash for s in part],
                },
            )
            if self.packet_mode:
                self.packet_ledger.apply(packet, candidates)
            else:
                evidence = packet.to_evidence()
                # Replace the same contextual retrieval observation, not an independent vote.
                evidence.kind = "retrieval"
                self.memory.replace_evidence(evidence, candidates)
            if decision["decision"] != "provisional":
                for h in self.memory.hypotheses[target.span_id]:
                    if h.status == "PROVISIONALLY_GROUNDED":
                        h.status = "ACTIVE"
        return decisions

    async def perceive(self, message, recent, budget):
        affected = []
        try:
            budget.check()
            context = assemble_context(
                message, recent, self.context_chars, self.context_messages
            )
            spans, relations = await self.runner.call(
                self.extractor, "extract", (message,), budget
            )
            for span in spans:
                if (
                    message.content[span.start_offset : span.end_offset]
                    != span.surface_form
                ):
                    raise ValueError("Extractor returned incorrect source offsets")
                if self.packet_mode:
                    span.provenance.setdefault("source_id", message.source_id)
                    span.provenance.setdefault("timestamp", message.timestamp)
                self.spans[span.span_id] = span
            # Re-encode preceding mentions while they are still in bounded context.
            eligible = [
                s
                for s in self.spans.values()
                if s.message_id in context.message_ids
                and s.span_type not in {"EVENT", "NEGATION", "MODALITY", "QUANTITY"}
            ]
            # Current mentions first; old ambiguous mentions remain eligible for retrospective revision.
            eligible.sort(
                key=lambda s: (
                    s.message_id != message.message_id,
                    s.span_type not in {"CONCEPT", "ENTITY"},
                    s.start_offset,
                )
            )
            eligible = eligible[: self.max_spans]
            affected = [s.span_id for s in eligible]
            for target in eligible:
                if target.span_id not in self.memory.candidates:
                    self._activate(target, [], context)
            for relation in relations:
                self.memory.add_relation(relation)
            yield self._update(
                message,
                "provisional",
                affected,
                calibration_configured=self.calibrator is not None,
                context_id=context.context_id,
                context_message_ids=context.message_ids,
                extraction=(
                    "heuristic"
                    if self.extractor.__class__.__name__ == "ConservativeExtractor"
                    else "parser"
                ),
            )
            current_embeddings = {s.span_id: [] for s in eligible}
            stages = [f"encoder:{i}" for i in range(len(self.encoders))]
            if self.candidate_scorer:
                stages.append("candidate")
            if self.reasoner:
                stages.append("reasoner")
            selected = (
                self.anytime_policy.select(
                    stages, budget.remaining, budget.max_operations - budget.operations
                )
                if self.anytime_policy
                else stages
            )
            # A native-width map contains millions of scalar values. Hash its
            # immutable record once per perception call, not twice per span.
            # Recompute on the next call so an explicitly changed map cannot
            # inherit a stale provenance identifier.
            prepared_transformations = [
                (transform, transform.transformation_id)
                for transform in self.transformations
            ]
            for encoder_index, encoder in enumerate(self.encoders):
                if f"encoder:{encoder_index}" not in selected:
                    continue
                budget.check()
                try:
                    embeddings = await self.runner.call(
                        encoder, "encode_spans", (context, eligible), budget
                    )
                except RuntimeError as error:
                    yield self._update(
                        message,
                        "encoder_error",
                        affected,
                        error=str(error),
                        encoder=encoder.capabilities(),
                    )
                    continue
                if sorted(e.span_id for e in embeddings) != sorted(affected):
                    raise ValueError(
                        "Encoder must return exactly one embedding for each requested span"
                    )
                for embedding in embeddings:
                    budget.check()
                    self.semantic_spaces[embedding.space.space_id] = embedding.space
                    if (
                        embedding.span_id not in current_embeddings
                        or embedding.context_reference != context.context_id
                    ):
                        raise ValueError(
                            "Encoder returned an unexpected span or context"
                        )
                    self.embeddings[(embedding.span_id, embedding.space.space_id)] = (
                        embedding
                    )
                    current_embeddings[embedding.span_id].append(embedding)
                    for transform, transformation_id in prepared_transformations:
                        if embedding.space.space_id != transform.source_space_id:
                            continue
                        # Target metadata is registered separately; align for retrieval without falsifying native provenance.
                        target = self.semantic_spaces.get(transform.target_space_id)
                        if target is not None:
                            aligned = ContextualEmbedding(
                                "embedding:"
                                + digest(
                                    [
                                        embedding.embedding_id,
                                        transformation_id,
                                    ]
                                ),
                                embedding.span_id,
                                target,
                                transform.apply(
                                    embedding.vector, embedding.space.space_id
                                ).tolist(),
                                context.context_id,
                                {
                                    **embedding.provenance,
                                    "native_embedding_id": embedding.embedding_id,
                                    "native_space_id": embedding.space.space_id,
                                    "transformation_ids": [transformation_id],
                                    "aligned": True,
                                    "independent_evidence": False,
                                },
                            )
                            current_embeddings[embedding.span_id].append(aligned)
                    target_span = self.spans[embedding.span_id]
                    self._activate(
                        target_span, current_embeddings[embedding.span_id], context
                    )
                    hypotheses = self.memory.hypotheses[embedding.span_id]
                    if target_span.message_id not in context.provenance.get(
                        "replay_aliases", {}
                    ) and not any(
                        h.status in {"PROVISIONALLY_GROUNDED", "GROUNDED"}
                        for h in hypotheses
                    ):
                        self.unknowns.observe(
                            target_span.message_id + ":" + target_span.span_id,
                            embedding,
                            target_span.provenance.get("source_id", "unknown"),
                            target_span.surface_form,
                        )
                budget.check()
                yield self._update(
                    message,
                    "encoded",
                    affected,
                    encoder=encoder.capabilities(),
                    calibration_configured=self.calibrator is not None,
                    operations=budget.operations,
                    remaining_seconds=budget.remaining,
                )
                if (
                    affected
                    and self.candidate_scorer is None
                    and self.anytime_policy is None
                    and not self.reasoner_snapshot_owner
                    and all(
                        any(
                            h.status == "PROVISIONALLY_GROUNDED"
                            for h in self.memory.hypotheses[s]
                        )
                        for s in affected
                    )
                ):
                    yield self._update(
                        message,
                        "complete",
                        affected,
                        stop_reason="calibrated confidence",
                    )
                    return
            if self.candidate_scorer and "candidate" in selected:
                try:
                    decisions = await self._score_candidates(
                        eligible, context, current_embeddings, budget
                    )
                    yield self._update(
                        message,
                        "candidate_scored",
                        affected,
                        decisions=decisions,
                        operations=budget.operations,
                        remaining_seconds=budget.remaining,
                    )
                except RuntimeError as error:
                    yield self._update(
                        message, "candidate_error", affected, error=str(error)
                    )
            if self.reasoner and "reasoner" in selected:
                budget.reserve()
                evidence = await asyncio.wait_for(
                    self.reasoner.refine(
                        [
                            h
                            for s in affected
                            for h in self.memory.hypotheses.get(s, [])
                        ],
                        list(self.memory.relations.values()),
                        budget,
                    ),
                    timeout=budget.remaining,
                )
                budget.check()
                if self.reasoner_snapshot_owner:
                    from .derived import reconcile_reasoner_snapshot

                    reconcile_reasoner_snapshot(
                        self.memory,
                        evidence,
                        affected,
                        self.reasoner_snapshot_owner,
                        getattr(self, "packet_ledger", None),
                    )
                else:
                    for item in evidence:
                        self.memory.add_evidence(item)
                yield self._update(message, "reasoned", affected)
            yield self._update(
                message,
                "complete",
                affected,
                stop_reason="available evidence exhausted",
                unresolved=True,
                operations=budget.operations,
                remaining_seconds=budget.remaining,
                discovery_proposals=self.unknowns.propose(),
                selected_stages=selected,
                anytime_policy_id=(
                    self.anytime_policy.policy_id if self.anytime_policy else None
                ),
            )
        except (BudgetExhausted, asyncio.TimeoutError) as error:
            yield self._update(
                message,
                "suspended",
                affected,
                stop_reason=str(error) or "deadline",
                operations=budget.operations,
            )
        except asyncio.CancelledError:
            yield self._update(
                message, "cancelled", affected, stop_reason="cancellation"
            )
            # A caller cancellation (including Ctrl-C in asyncio.run) must still
            # unwind the persistent worker. A budget cancellation is a normal result.
            if not budget.cancelled.is_set():
                raise

    def close(self):
        self.runner.close()
