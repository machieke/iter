"""Optional encoders. Native token pooling and marked-target API embeddings are distinct spaces."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.request import Request, urlopen

import numpy as np

from .alignment import normalize
from .contracts import ContextualEmbedding, SemanticSpace, digest


@dataclass
class EncodedContext:
    context: object
    offsets: list
    token_vectors: object
    space: SemanticSpace


def pool_span(encoded, span, weights=None):
    start, end = encoded.context.locate(
        span.message_id, span.start_offset, span.end_offset
    )
    indices = [
        i for i, (a, b) in enumerate(encoded.offsets) if a < b and a < end and b > start
    ]
    if not indices:
        raise ValueError("Span has no encoded tokens")
    # Reject silent truncation; every non-whitespace character must have token coverage.
    for pos in range(start, end):
        if not encoded.context.text[pos].isspace() and not any(
            encoded.offsets[i][0] <= pos < encoded.offsets[i][1] for i in indices
        ):
            raise ValueError("Tokenizer did not cover the complete span")
    values = np.asarray(encoded.token_vectors)[indices]
    strategy = encoded.space.pooling_strategy
    if strategy == "mean":
        vector = values.mean(axis=0)
    elif strategy == "first-token":
        vector = values[0]
    elif strategy == "weighted":
        if (
            weights is None
            or len(weights) != len(indices)
            or np.any(np.asarray(weights) < 0)
            or sum(weights) <= 0
        ):
            raise ValueError("Weighted pooling requires positive finite token weights")
        vector = np.average(values, axis=0, weights=weights)
    else:
        raise ValueError("Unsupported pooling strategy: " + strategy)
    if encoded.space.normalization == "l2":
        vector = normalize(vector)
    return ContextualEmbedding(
        "embedding:"
        + digest([span.span_id, encoded.context.context_id, encoded.space.space_id]),
        span.span_id,
        encoded.space,
        vector.tolist(),
        encoded.context.context_id,
        {
            "method": "native-token-pooling",
            "token_indices": indices,
            "observation_ids": encoded.context.provenance.get(
                "observation_ids", encoded.context.message_ids
            ),
        },
    )


class TransformerEncoder:
    def __init__(
        self,
        model_id,
        revision,
        layer="last_hidden_state",
        pooling="mean",
        device="cpu",
        local_files_only=True,
        max_tokens=512,
        normalization="l2",
        preprocessing="unaltered-text-v1",
    ):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(
                "Native encoder revisions must be pinned repository commit hashes"
            )
        if pooling not in {"mean", "first-token"}:
            raise ValueError("Configured native pooling must be mean or first-token")
        if normalization not in {"l2", "none"} or not preprocessing:
            raise ValueError("Explicit valid normalization and preprocessing required")
        self.model_id, self.revision = model_id, revision
        self.layer, self.pooling, self.device = str(layer), pooling, device
        self.local_files_only, self.max_tokens = local_files_only, max_tokens
        self.normalization, self.preprocessing = normalization, preprocessing
        self.tokenizer = self.model = None
        self.forward_passes = 0

    def capabilities(self):
        return {
            "native_tokens": True,
            "late_chunking": True,
            "multiple_spans_per_pass": True,
            "model_id": self.model_id,
            "revision": self.revision,
            "hard_cancellation": False,
        }

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        options = dict(
            revision=self.revision,
            local_files_only=self.local_files_only,
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, use_fast=True, **options
        )
        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer with character offsets is required")
        self.model = (
            AutoModel.from_pretrained(self.model_id, use_safetensors=True, **options)
            .to(self.device)
            .eval()
        )

    def encode_context(self, context):
        import torch

        self._load()
        tokens = self.tokenizer(
            context.text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=False,
        )
        if tokens["input_ids"].shape[1] > min(
            self.max_tokens, self.tokenizer.model_max_length
        ):
            raise ValueError(
                "Context exceeds encoder token budget; refusing silent truncation"
            )
        offsets = tokens.pop("offset_mapping")[0].tolist()
        with torch.inference_mode():
            output = self.model(
                **{k: v.to(self.device) for k, v in tokens.items()},
                output_hidden_states=self.layer != "last_hidden_state",
            )
        self.forward_passes += 1
        hidden = (
            output.last_hidden_state
            if self.layer == "last_hidden_state"
            else output.hidden_states[int(self.layer)]
        )
        vectors = hidden[0].detach().cpu().float().numpy()
        space = SemanticSpace(
            self.model_id,
            self.revision,
            self.layer,
            self.pooling,
            vectors.shape[1],
            normalization=self.normalization,
            preprocessing=self.preprocessing,
        )
        return EncodedContext(context, offsets, vectors, space)

    def pool_span(self, encoded_context, span):
        return pool_span(encoded_context, span)

    def encode_spans(self, context, spans):
        if not spans:
            return []
        encoded = self.encode_context(context)
        return [self.pool_span(encoded, s) for s in spans]


class MarkedTargetEncoder:
    """User-configured embedding endpoint. No implicit fallback or remote service selection."""

    def __init__(
        self,
        endpoint,
        model_id,
        revision,
        dimension,
        api_key="",
        timeout=10,
        transport=None,
    ):
        self.endpoint, self.api_key, self.timeout = endpoint, api_key, timeout
        self.space = SemanticSpace(
            model_id,
            revision,
            "opaque",
            "marked-target-api-v1",
            dimension,
            preprocessing="context-with-target-markers-v1",
        )
        self.transport = transport

    def capabilities(self):
        return {
            "native_tokens": False,
            "late_chunking": False,
            "multiple_spans_per_pass": False,
            "model_id": self.space.model_id,
            "revision": self.space.model_revision,
            "hard_cancellation": False,
        }

    def encode_spans(self, context, spans):
        if not spans:
            return []
        texts = []
        for span in spans:
            start, end = context.locate(
                span.message_id, span.start_offset, span.end_offset
            )
            texts.append(
                context.text[:start]
                + "<target>"
                + context.text[start:end]
                + "</target>"
                + context.text[end:]
            )
        payload = {"model": self.space.model_id, "input": texts}
        if self.transport:
            response = self.transport(payload)
        else:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = "Bearer " + self.api_key
            request = Request(
                self.endpoint, json.dumps(payload).encode(), headers, method="POST"
            )
            with urlopen(request, timeout=self.timeout) as connection:
                response = json.load(connection)
        rows = sorted(response["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(spans))):
            raise ValueError("Embedding API returned incomplete or duplicate indices")
        return [
            ContextualEmbedding(
                "embedding:"
                + digest([s.span_id, context.context_id, self.space.space_id]),
                s.span_id,
                self.space,
                normalize(row["embedding"]).tolist(),
                context.context_id,
                {
                    "method": "marked-target-api",
                    "late_chunking": False,
                    "observation_ids": context.provenance.get(
                        "observation_ids", context.message_ids
                    ),
                },
            )
            for s, row in zip(spans, rows)
        ]
