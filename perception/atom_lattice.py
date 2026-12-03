"""Input-derived overlapping occurrence lattice with model-independent IDs."""

from __future__ import annotations

import re

from .atomspace import identity

WORD = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)


def occurrence(message, components, kinds=(), head=None):
    components = sorted([list(p) for p in components])
    if not components or any(
        a < 0 or b <= a or b > len(message.content) for a, b in components
    ):
        raise ValueError("Invalid source component offsets")
    if any(b > c for (_, b), (c, _) in zip(components, components[1:])):
        raise ValueError("Overlapping components must be coalesced")
    return dict(
        id=identity("occurrence", message.message_id, components),
        message=message.message_id,
        components=components,
        surface=" … ".join(message.content[a:b] for a, b in components),
        kinds=sorted(set(kinds)),
        head=head,
    )


def occurrence_atoms(row, extractor):
    return [
        [
            "Occurrence",
            row["id"],
            row["message"],
            row["components"],
            row["surface"],
            "EXACT_UNICODE_OFFSETS",
        ],
        *[
            ["Annotation", row["id"], kind, extractor, "PROPOSED"]
            for kind in row["kinds"]
        ],
    ]


class LatticeExtractor:
    def __init__(self, model="en_core_web_sm", max_spans=96):
        self.model, self.max_spans = model, max_spans
        self.nlp = None

    def cheap(self, message):
        return [
            occurrence(message, [[m.start(), m.end()]], ["TOKEN"])
            for m in list(WORD.finditer(message.content))[: self.max_spans]
        ]

    def parse(self, message):
        if self.nlp is None:
            import spacy

            self.nlp = spacy.load(self.model)
        return self.nlp(message.content)

    def extract(self, message, mode="hierarchical", aliases=()):
        doc = self.parse(message)
        found = {}

        def add(a, b, kind, head=None):
            key = (a, b)
            if a >= b:
                return
            if key not in found:
                found[key] = occurrence(message, [[a, b]], [], head)
            found[key]["kinds"] = sorted(set(found[key]["kinds"] + [kind]))
            if head is not None:
                found[key]["head"] = head

        if mode == "whole":
            add(0, len(message.content), "DISCOURSE")
        elif mode == "fixed":
            tokens = [m for m in WORD.finditer(message.content)]
            for start in range(0, len(tokens), 8):
                group = tokens[start : start + 12]
                if group:
                    add(group[0].start(), group[-1].end(), "WINDOW")
        else:
            for token in doc:
                if token.pos_ in {"NOUN", "PROPN", "PRON", "VERB", "AUX", "ADJ"}:
                    add(token.idx, token.idx + len(token.text), token.pos_, token.i)
            for entity in doc.ents:
                add(entity.start_char, entity.end_char, "ENTITY", entity.root.i)
            for chunk in doc.noun_chunks:
                add(chunk.start_char, chunk.end_char, "NOUN_PHRASE", chunk.root.i)
            if mode == "hierarchical":
                for sentence in doc.sents:
                    add(
                        sentence.start_char,
                        sentence.end_char,
                        "PROPOSITION",
                        sentence.root.i,
                    )
                for token in doc:
                    if token.pos_ == "VERB":
                        subtree = list(token.subtree)
                        add(
                            min(t.idx for t in subtree),
                            max(t.idx + len(t.text) for t in subtree),
                            "EVENT",
                            token.i,
                        )
                for alias in aliases:
                    if len(alias) < 2:
                        continue
                    for m in re.finditer(
                        r"(?<!\w)" + re.escape(alias) + r"(?!\w)", message.content, re.I
                    ):
                        add(m.start(), m.end(), "KNOWLEDGE_ALIAS")
        values = sorted(
            found.values(),
            key=lambda r: (
                not bool(
                    set(r["kinds"])
                    & {"ENTITY", "NOUN_PHRASE", "VERB", "KNOWLEDGE_ALIAS"}
                ),
                r["components"],
                r["id"],
            ),
        )
        omitted = max(0, len(values) - self.max_spans)
        values = sorted(values[: self.max_spans], key=lambda r: r["components"])
        for row in values:
            if row["head"] is not None:
                row["head_offset"] = doc[row["head"]].idx
        edges = []
        for parent in values:
            a, b = parent["components"][0]
            for child in values:
                c, d = child["components"][0]
                if a <= c and d <= b and (a, b) != (c, d):
                    edges.append(["Contains", parent["id"], child["id"]])
        return (
            doc,
            values,
            edges,
            dict(
                proposed=len(found),
                retained=len(values),
                omitted=omitted,
                extractor=self.model,
                mode=mode,
                offsets="half-open Unicode code points",
                discontinuous_policy="Explicit component intervals supported; parser's contiguous spans are not relabeled discontinuous",
            ),
        )


def embedding_boundaries(message, words, vectors, threshold=0.5, max_words=12):
    """Fixed secondary control: split contextual word vectors at cosine jumps.

    This proposes occurrences only, using no annotations or world identities.
    The caller reports the word cap and additional encoder forward.
    """
    import numpy as np

    if len(words) != len(vectors) or max_words < 1:
        raise ValueError("Matched word vectors and a positive span bound are required")
    if not words:
        return []
    rows = []
    start = 0
    for i in range(1, len(words) + 1):
        stop = i == len(words) or i - start >= max_words
        if not stop:
            a, b = (
                np.asarray(vectors[i - 1], dtype=np.float64),
                np.asarray(vectors[i], dtype=np.float64),
            )
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Finite nonzero contextual word vectors required")
            gap = message.content[
                words[i - 1]["components"][-1][1] : words[i]["components"][0][0]
            ]
            stop = float(a @ b / norm) < threshold or any(
                p in gap for p in (".", "!", "?", "\n")
            )
        if stop:
            rows.append(
                occurrence(
                    message,
                    [
                        [
                            words[start]["components"][0][0],
                            words[i - 1]["components"][-1][1],
                        ]
                    ],
                    ["EMBEDDING_BOUNDARY"],
                )
            )
            start = i
    return rows
