"""Composable observation adapter retaining uncertain references and corrections."""

import re

from .contracts import RelationHypothesis, digest


class ObservationExtractor:
    """Adds attributed alternatives to a replaceable span/dependency extractor.

    This is a conservative adapter, not a learned coreference resolver. Ambiguous
    links never become automatic retractions or asserted world facts.
    """

    def __init__(self, extractor, max_referents=8):
        if max_referents < 1:
            raise ValueError("Reference alternative budget must be positive")
        self.extractor, self.max_referents = extractor, max_referents

    def extract(self, message):
        spans, relations = self.extractor.extract(message)
        ordered = sorted(spans, key=lambda s: (s.start_offset, s.end_offset, s.span_id))
        for target in ordered:
            if target.span_type != "REFERENCE":
                continue
            previous = [
                s
                for s in ordered
                if s.end_offset <= target.start_offset
                and s.span_type in {"ENTITY", "CONCEPT"}
            ]
            previous = sorted(previous, key=lambda s: (-s.end_offset, s.start_offset))[
                : self.max_referents
            ]
            target.provenance["reference_resolution"] = "unresolved"
            target.provenance["referent_alternatives"] = [s.span_id for s in previous]
            for other in previous:
                relations.append(
                    self._relation(
                        message,
                        target,
                        "possible-coreference",
                        other,
                        dict(
                            scope="unresolved",
                            alternatives=[s.span_id for s in previous],
                            confidence=None,
                            validated_coreference=False,
                        ),
                    )
                )
        # Language cues propose links; they do not prove which earlier claim is withdrawn.
        for cue in re.finditer(
            r"\b(?:actually|instead|rather|correction)\b", message.content, re.I
        ):
            before = [
                s
                for s in ordered
                if s.end_offset <= cue.start()
                and s.span_type in {"ENTITY", "CONCEPT", "PROPERTY", "UNKNOWN"}
            ]
            after = [
                s
                for s in ordered
                if s.start_offset >= cue.end()
                and s.span_type in {"ENTITY", "CONCEPT", "PROPERTY", "UNKNOWN"}
            ]
            if before and after:
                left = max(before, key=lambda s: (s.end_offset, -s.start_offset))
                right = min(after, key=lambda s: (s.start_offset, s.end_offset))
                relations.append(
                    self._relation(
                        message,
                        right,
                        "possible-correction",
                        left,
                        dict(
                            cue_start=cue.start(),
                            cue_end=cue.end(),
                            scope="unresolved",
                            retraction_target_candidates=[left.span_id],
                            automatic_retraction=False,
                        ),
                    )
                )
        for relation in relations:
            relation.qualifiers.setdefault("source_id", message.source_id)
            relation.qualifiers.setdefault("timestamp", message.timestamp)
            relation.qualifiers.setdefault("epistemic_status", "reported_claim")
            relation.qualifiers.setdefault("scope", "unresolved")
        return spans, relations

    @staticmethod
    def _relation(message, subject, predicate, obj, qualifiers):
        return RelationHypothesis(
            "relation:"
            + digest(
                [
                    message.message_id,
                    subject.span_id,
                    predicate,
                    obj.span_id,
                    qualifiers,
                ]
            ),
            message.message_id,
            subject.span_id,
            predicate,
            obj.span_id,
            qualifiers,
            [message.message_id],
            [subject.span_id, obj.span_id],
            provenance={"adapter": "observations-v1", "asserted_fact": False},
        )
