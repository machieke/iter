"""Incremental perception with explicit uncertainty and optional refinement backends."""

from __future__ import annotations

import asyncio

from .calibration import relative_features
from .context import assemble_context
from .contracts import (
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
        self.runner = runner or ProcessRunner()
        self.memory, self.spans, self.embeddings, self.unknowns = (
            WorkingMemory(
                unknown_prior=calibrator.unknown_prior if calibrator else 0.2
            ),
            {},
            {},
            UnknownBuffer(),
        )

    def restore(self, state):
        if state:
            self.memory = WorkingMemory.restore(state["memory"])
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

    def snapshot(self):
        return {
            "schema_version": 1,
            "memory": self.memory.snapshot(),
            "spans": [record(s) for s in self.spans.values()],
            "embeddings": [record(e) for e in self.embeddings.values()],
            "unknowns": list(self.unknowns.observations.values()),
        }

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
            self.memory.replace_evidence(evidence, candidates)
        else:
            self.memory.activate(target.span_id, candidates)
        return candidates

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
                extraction="heuristic"
                if self.extractor.__class__.__name__ == "ConservativeExtractor"
                else "parser",
            )
            current_embeddings = {s.span_id: [] for s in eligible}
            for encoder in self.encoders:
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
                    for transform in self.transformations:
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
                                        transform.transformation_id,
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
                                    "transformation_ids": [transform.transformation_id],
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
                yield self._update(
                    message,
                    "encoded",
                    affected,
                    encoder=encoder.capabilities(),
                    calibration_configured=self.calibrator is not None,
                    operations=budget.operations,
                    remaining_seconds=budget.remaining,
                )
                if affected and all(
                    any(
                        h.status == "PROVISIONALLY_GROUNDED"
                        for h in self.memory.hypotheses[s]
                    )
                    for s in affected
                ):
                    yield self._update(
                        message,
                        "complete",
                        affected,
                        stop_reason="calibrated confidence",
                    )
                    return
            if self.reasoner:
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
