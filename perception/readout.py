"""Occurrence-specific contextual readouts; never advertised as late chunking."""

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np

from .contracts import ContextualEmbedding, SemanticSpace, digest

MODES = {
    "native",
    "final-token",
    "eos",
    "repeat-target",
    "marked-context",
    "whole-message",
}


@dataclass(frozen=True)
class ContextAccess:
    attention_direction: str
    context_tokens: int
    mode: str
    offset_convention: str = "unicode-codepoints-half-open-v1"
    carrier_version: str = "json-occurrence-readout-v1"

    def __post_init__(self):
        if self.attention_direction not in {"causal", "bidirectional", "opaque"}:
            raise ValueError("An explicit attention capability is required")
        if self.context_tokens < 1 or self.mode not in MODES:
            raise ValueError("Invalid context budget or readout mode")

    @property
    def suffix_access(self):
        if self.attention_direction == "opaque":
            return None
        return self.attention_direction == "bidirectional" or self.mode != "native"


def carrier(row, mode, eos=None):
    """Return a carrier plus a real character span, retaining the exact occurrence.

    JSON quoting makes embedded delimiters unambiguous in the transport. It is
    not a claim that neural representations are immune to adversarial content.
    """
    text, start, end = row["text"], row["start"], row["end"]
    if (
        not isinstance(text, str)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        raise ValueError("Context and integer character offsets are required")
    if not 0 <= start < end <= len(text):
        raise ValueError("Invalid target occurrence")
    if mode not in MODES:
        raise ValueError("Unsupported readout mode")
    if mode in {"native", "whole-message"}:
        return dict(text=text, start=start, end=end)
    fields = dict(
        context=text, occurrence=dict(start=start, end=end, surface=text[start:end])
    )
    if mode == "marked-context":
        fields = dict(
            before=text[:start],
            target=text[start:end],
            after=text[end:],
            occurrence=dict(start=start, end=end),
        )
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    if mode == "repeat-target":
        # The quoted target occurs after the complete context and exact offsets.
        quoted = json.dumps(text[start:end], ensure_ascii=False)
        prefix = payload + "\nTarget occurrence: "
        return dict(
            text=prefix + quoted,
            start=len(prefix) + 1,
            end=len(prefix) + len(quoted) - 1,
        )
    if mode == "eos":
        if not eos:
            raise ValueError("EOS readout requires an existing tokenizer EOS token")
        # Offset coverage must refer to ordinary text, not a zero-offset special token.
        payload += "\nSemantic readout: meaning"
        start = len(payload) - len("meaning")
        return dict(text=payload + eos, start=start, end=len(payload))
    payload += "\nSemantic readout: meaning"
    return dict(text=payload, start=len(payload) - len("meaning"), end=len(payload))


class TargetReadoutEncoder:
    """Wrap an explicit record encoder with occurrence-specific data carriers.

    The backend supplies exact tokenization, native pooling and local loading.
    Each distinct context/occurrence can require separate model inference.
    """

    def __init__(
        self, backend, mode="final-token", attention_direction=None, cache_entries=256
    ):
        self.backend = backend
        self.contract = backend.contract
        if self.contract.representation != "native-span":
            raise ValueError("Readout backend must not apply another input carrier")
        if attention_direction is None:
            attention_direction = "causal" if self.contract.causal else "bidirectional"
        if attention_direction != "opaque" and (
            (attention_direction == "causal") != self.contract.causal
        ):
            raise ValueError("Attention capability contradicts the backend contract")
        self.access = ContextAccess(attention_direction, backend.max_tokens, mode)
        if mode in {"final-token", "eos"} and self.contract.pooling != "last-token":
            raise ValueError("Final-token/EOS readout must pool the final active token")
        if mode == "repeat-target" and self.contract.pooling not in {
            "first",
            "last",
            "mean",
        }:
            raise ValueError("Repeated target must use explicit target span pooling")
        if mode in {
            "marked-context",
            "whole-message",
        } and self.contract.pooling not in {"cls", "sentence-mean", "last-token"}:
            raise ValueError("Documented-output modes require final-output pooling")
        if self.contract.causal and mode != "native" and self.contract.pooling == "cls":
            raise ValueError(
                "A causal first-position CLS pool cannot read later context"
            )
        if cache_entries < 0:
            raise ValueError("Cache size cannot be negative")
        self.cache_entries, self.cache = cache_entries, OrderedDict()
        self.encoded_occurrences = self.cache_hits = 0

    @property
    def space(self):
        base = self.contract.space
        return SemanticSpace(
            base.model_id,
            base.model_revision,
            base.layer_id,
            base.pooling_strategy,
            base.dimension,
            base.normalization,
            "context-access-v1:" + digest([asdict(self.contract), asdict(self.access)]),
        )

    @property
    def forward_passes(self):
        return self.backend.forward_passes

    @property
    def tokens(self):
        return self.backend.tokens

    def capabilities(self):
        return self.backend.capabilities() | dict(
            space_id=self.space.space_id,
            context_access=asdict(self.access),
            structural_suffix_access=self.access.suffix_access,
            late_chunking=self.access.mode == "native"
            and self.access.attention_direction == "bidirectional",
            multiple_spans_per_pass=self.access.mode in {"native", "whole-message"},
            target_conditioned=self.access.mode not in {"native", "whole-message"},
            per_occurrence_inference=self.access.mode
            not in {"native", "whole-message"},
        )

    def encode_records(self, records, views=None, role="query"):
        if role not in {"query", "document"}:
            raise ValueError("Unknown embedding role")
        if views and views != [(self.contract.layer, self.contract.pooling)]:
            raise ValueError("Readout views cannot differ from the declared space")
        if self.backend.max_tokens != self.access.context_tokens:
            raise ValueError("Context budget changed without changing semantic space")
        if self.backend.contract != self.contract:
            raise ValueError("Backend representation changed without changing readout space")
        eos = None
        if self.access.mode == "eos":
            self.backend._load()
            eos = self.backend.tokenizer.eos_token
            if not eos:
                raise ValueError("Checkpoint has no EOS readout capability")
        keys, pending, transformed = [], OrderedDict(), []
        for row in records:
            item = carrier(row, self.access.mode, eos)
            key = digest(
                [self.space.space_id, role, row["text"], row["start"], row["end"]]
            )
            keys.append(key)
            if key in self.cache:
                self.cache_hits += 1
                self.cache.move_to_end(key)
            elif key not in pending:
                pending[key] = len(transformed)
                transformed.append(item)
        available = {k: self.cache[k] for k in keys if k in self.cache}
        if transformed:
            encoded = self.backend.encode_records(transformed, role=role)[0]
            if (
                encoded.shape != (len(transformed), self.contract.output_width)
                or not np.isfinite(encoded).all()
            ):
                raise ValueError("Readout backend returned invalid vectors")
            self.encoded_occurrences += len(transformed)
            for key, index in pending.items():
                value = encoded[index].copy()
                available[key] = value
                if self.cache_entries:
                    self.cache[key] = value
                    while len(self.cache) > self.cache_entries:
                        self.cache.popitem(last=False)
        if not keys:
            return np.empty((1, 0, self.contract.output_width), dtype=np.float32)
        return np.stack([available[k] for k in keys])[None, ...]

    def encode_spans(self, context, spans):
        rows = []
        for span in spans:
            start, end = context.locate(
                span.message_id, span.start_offset, span.end_offset
            )
            rows.append(dict(text=context.text, start=start, end=end))
        vectors = self.encode_records(rows)[0]
        return [
            ContextualEmbedding(
                "embedding:"
                + digest([self.space.space_id, context.context_id, span.span_id]),
                span.span_id,
                self.space,
                vector.tolist(),
                context.context_id,
                dict(
                    observation_ids=context.provenance.get(
                        "observation_ids", context.message_ids
                    ),
                    context_access=asdict(self.access),
                    occurrence=dict(start=row["start"], end=row["end"]),
                    representation_contract=asdict(self.contract),
                    independent_evidence=False,
                ),
            )
            for span, row, vector in zip(spans, rows, vectors)
        ]
