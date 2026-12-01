"""Bounded context and conservative extraction with exact Unicode character offsets."""

from __future__ import annotations

import re
from typing import List

from .contracts import (
    Context,
    Message,
    OffsetMapping,
    RelationHypothesis,
    SemanticSpan,
    digest,
)


def assemble_context(
    current: Message,
    recent: List[Message],
    max_chars: int = 6000,
    max_messages: int = 8,
    relevant: List[Message] = (),
) -> Context:
    if max_chars < 1 or max_messages < 1:
        raise ValueError("Context limits must be positive")
    if len(current.content) > max_chars:
        raise ValueError(
            "Current message exceeds context budget; split explicitly before encoding"
        )
    selected, used, seen = [], len(current.content), {current.message_id}
    # Caller supplies relevant memories explicitly; never search every episode by default.
    for msg in reversed(list(relevant) + list(recent)):
        if msg.conversation_id != current.conversation_id or msg.message_id in seen:
            continue
        if len(selected) + 1 >= max_messages:
            break
        if used + len(msg.content) + 1 <= max_chars:
            selected.append(msg)
            used += len(msg.content) + 1
            seen.add(msg.message_id)
    selected = list(reversed(selected)) + [current]
    available = {
        m.message_id: m
        for m in list(relevant) + list(recent) + [current]
        if m.conversation_id == current.conversation_id
    }
    parts, mappings, position, canonical, aliases = [], [], 0, {}, {}
    observation_ids, included_ids = [], []
    for msg in selected:
        original, visited = msg, set()
        while original.provenance.get("repeats_message_id"):
            if original.message_id in visited:
                raise ValueError("Cyclic replay provenance")
            visited.add(original.message_id)
            referenced = available.get(original.provenance["repeats_message_id"])
            if referenced is None:
                raise ValueError("Replay references an unavailable source message")
            if referenced.content != original.content:
                raise ValueError(
                    "Replay content differs from its referenced observation"
                )
            original = referenced
        if original.message_id not in canonical:
            parts.append(original.content)
            canonical[original.message_id] = (position, original)
            position += len(original.content) + 1
            observation_ids.append(
                original.provenance.get("observation_id", original.message_id)
            )
        start, _ = canonical[original.message_id]
        mappings.append(
            OffsetMapping(
                msg.message_id,
                0,
                len(msg.content),
                start,
                start + len(msg.content),
            )
        )
        included_ids.append(msg.message_id)
        if original.message_id != msg.message_id:
            aliases[msg.message_id] = original.message_id
            if original.message_id not in included_ids:
                mappings.append(
                    OffsetMapping(
                        original.message_id,
                        0,
                        len(original.content),
                        start,
                        start + len(original.content),
                    )
                )
                included_ids.append(original.message_id)
    text = "\n".join(parts)
    return Context(
        "context:" + digest([(m.message_id, m.content) for _, m in canonical.values()]),
        text,
        mappings,
        included_ids,
        {
            "assembly": "bounded-whole-messages-v2",
            "observation_ids": list(dict.fromkeys(observation_ids)),
            "replay_aliases": aliases,
        },
    )


TOKEN = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)
NEGATION = {"no", "not", "never", "without", "neither", "nor", "n't"}
MODALITY = {"might", "may", "could", "would", "should", "possibly", "perhaps"}
REFERENCES = {
    "it",
    "its",
    "they",
    "their",
    "them",
    "he",
    "his",
    "she",
    "her",
    "this",
    "that",
}


def span(
    message, start, end, kind="UNKNOWN", confidence=0.0, extractor="conservative-v1"
):
    return SemanticSpan(
        "span:" + digest([message.message_id, start, end, kind, extractor]),
        message.message_id,
        start,
        end,
        message.content[start:end],
        kind,
        extraction_confidence=confidence,
        provenance={
            "extractor": extractor,
            "source_id": message.source_id,
            "timestamp": message.timestamp,
        },
    )


class ConservativeExtractor:
    """Offline baseline: words, alias phrases and clauses. Does not invent dependency parses."""

    def __init__(self, aliases=(), max_spans=256):
        self.aliases = sorted(set(aliases), key=lambda x: (-len(x), x))
        self.max_spans = max_spans

    def extract(self, message):
        found = {}

        def add(start, end, kind, confidence):
            found[(start, end, kind)] = span(message, start, end, kind, confidence)

        for match in TOKEN.finditer(message.content):
            word = match.group().casefold()
            kind = (
                "NEGATION"
                if word in NEGATION or word.endswith("n't")
                else "MODALITY"
                if word in MODALITY
                else "REFERENCE"
                if word in REFERENCES
                else "QUANTITY"
                if word.isnumeric()
                else "UNKNOWN"
            )
            add(match.start(), match.end(), kind, 0.5)
        for alias in self.aliases:
            for match in re.finditer(
                r"(?<!\w)" + re.escape(alias) + r"(?!\w)", message.content, re.I
            ):
                found.pop((match.start(), match.end(), "UNKNOWN"), None)
                add(match.start(), match.end(), "CONCEPT", 0.7)
        for match in re.finditer(r"[^.!?\n]+", message.content):
            start = match.start() + len(match.group()) - len(match.group().lstrip())
            end = match.end() - len(match.group()) + len(match.group().rstrip())
            if start < end:
                add(start, end, "EVENT", 0.3)
        values = sorted(
            found.values(), key=lambda s: (s.start_offset, s.end_offset, s.span_type)
        )
        if len(values) > self.max_spans:
            # Keep qualifying language and known phrases ahead of unclassified tokens.
            values = sorted(
                values, key=lambda s: (s.span_type == "UNKNOWN", s.start_offset)
            )[: self.max_spans]
        for child in values:
            child.parent_span_ids = [
                parent.span_id
                for parent in values
                if parent.start_offset <= child.start_offset
                and child.end_offset <= parent.end_offset
                and (parent.start_offset, parent.end_offset)
                != (child.start_offset, child.end_offset)
            ]
        return values, []


class SpacyExtractor:
    """Optional dependency adapter. All extracted relationships remain attributed claims."""

    def __init__(self, model="en_core_web_sm", nlp=None):
        if nlp is None:
            import spacy

            nlp = spacy.load(model)
        self.nlp = nlp
        self.model = model

    def extract(self, message):
        doc = self.nlp(message.content)
        values, relations, by_bounds = [], [], {}

        def add(start, end, kind):
            key = (start, end, kind)
            if key not in by_bounds:
                by_bounds[key] = span(
                    message, start, end, kind, 0.0, "spacy:" + self.model
                )
                values.append(by_bounds[key])
            return by_bounds[key]

        for token in doc:
            if token.is_space or token.is_punct:
                continue
            lower = token.text.casefold()
            kind = (
                "NEGATION"
                if token.dep_ == "neg" or lower in NEGATION
                else "MODALITY"
                if lower in MODALITY
                else "REFERENCE"
                if token.pos_ == "PRON"
                else {
                    "PROPN": "ENTITY",
                    "NOUN": "CONCEPT",
                    "VERB": "ACTION",
                    "ADJ": "PROPERTY",
                    "NUM": "QUANTITY",
                }.get(token.pos_, "UNKNOWN")
            )
            add(token.idx, token.idx + len(token.text), kind)
        for ent in doc.ents:
            add(ent.start_char, ent.end_char, "ENTITY")
        if doc.has_annotation("DEP"):
            for chunk in doc.noun_chunks:
                add(chunk.start_char, chunk.end_char, "CONCEPT")
            for sentence in doc.sents:
                parent = add(sentence.start_char, sentence.end_char, "EVENT")
                words = [t.text.casefold() for t in sentence]
                qualifiers = {
                    "negation_present": any(t.dep_ == "neg" for t in sentence),
                    "modalities": [w for w in words if w in MODALITY],
                    "source_id": message.source_id,
                    "timestamp": message.timestamp,
                    "original_clause": sentence.text,
                    "scope": "unresolved",
                    "epistemic_status": "reported_claim",
                }
                for token in sentence:
                    if token.dep_ in {
                        "nsubj",
                        "nsubjpass",
                        "dobj",
                        "obj",
                        "poss",
                        "attr",
                        "pobj",
                        "advcl",
                    }:
                        left = add(
                            token.head.idx,
                            token.head.idx + len(token.head.text),
                            "UNKNOWN",
                        )
                        right = add(token.idx, token.idx + len(token.text), "UNKNOWN")
                        relations.append(
                            RelationHypothesis(
                                "relation:"
                                + digest([message.message_id, token.i, token.dep_]),
                                message.message_id,
                                left.span_id,
                                "dependency:" + token.dep_,
                                right.span_id,
                                dict(qualifiers),
                                [message.message_id],
                                [left.span_id, right.span_id],
                                provenance={
                                    "parser": self.model,
                                    "clause_span_id": parent.span_id,
                                },
                            )
                        )
        for child in values:
            child.parent_span_ids = [
                p.span_id
                for p in values
                if p.start_offset <= child.start_offset
                and child.end_offset <= p.end_offset
                and p.end_offset - p.start_offset
                > child.end_offset - child.start_offset
            ]
        return values, relations
