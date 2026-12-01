"""Capability-aware embedding adapters. Live transmission is explicitly disabled."""

import asyncio
import math
import os
from dataclasses import asdict, dataclass

import numpy as np

from .contracts import digest


@dataclass(frozen=True)
class ProviderCapability:
    provider: str
    model: str
    maximum_width: int
    dimensions: tuple
    endpoint: str
    key_environment: str
    max_batch: int
    max_input_tokens: int
    contextual_chunks: bool = False
    aliases_immutable: bool = False
    documentation: str = ""
    verified_date: str = "2026-12-01"


CAPABILITIES = {
    "text-embedding-3-small": ProviderCapability(
        "openai",
        "text-embedding-3-small",
        1536,
        (),
        "https://api.openai.com/v1/embeddings",
        "OPENAI_API_KEY",
        32,
        8192,
        documentation="https://developers.openai.com/api/docs/guides/embeddings",
    ),
    "text-embedding-3-large": ProviderCapability(
        "openai",
        "text-embedding-3-large",
        3072,
        (),
        "https://api.openai.com/v1/embeddings",
        "OPENAI_API_KEY",
        32,
        8192,
        documentation="https://developers.openai.com/api/docs/guides/embeddings",
    ),
    "gemini-embedding-2": ProviderCapability(
        "google",
        "gemini-embedding-2",
        3072,
        (768, 1536, 3072),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent",
        "GEMINI_API_KEY",
        1,
        8192,
        documentation="https://aistudio.google.com/docs/embeddings",
    ),
    "embed-v5.0-pro": ProviderCapability(
        "cohere",
        "embed-v5.0-pro",
        2048,
        (256, 512, 768, 1024, 1536, 2048),
        "https://api.cohere.com/v2/embed",
        "COHERE_API_KEY",
        32,
        128000,
        documentation="https://docs.cohere.com/docs/cohere-embed",
    ),
    "embed-v5.0-fast": ProviderCapability(
        "cohere",
        "embed-v5.0-fast",
        2048,
        (256, 512, 768, 1024, 1536, 2048),
        "https://api.cohere.com/v2/embed",
        "COHERE_API_KEY",
        32,
        128000,
        documentation="https://docs.cohere.com/docs/cohere-embed",
    ),
    "voyage-4": ProviderCapability(
        "voyage",
        "voyage-4",
        2048,
        (256, 512, 1024, 2048),
        "https://api.voyageai.com/v1/embeddings",
        "VOYAGE_API_KEY",
        32,
        32000,
        documentation="https://docs.voyageai.com/docs/embeddings",
    ),
    "voyage-context-4": ProviderCapability(
        "voyage",
        "voyage-context-4",
        2048,
        (256, 512, 1024, 2048),
        "https://api.voyageai.com/v1/contextualizedembeddings",
        "VOYAGE_API_KEY",
        1,
        32000,
        True,
        documentation="https://docs.voyageai.com/docs/contextualized-chunk-embeddings",
    ),
    "jina-embeddings-v4": ProviderCapability(
        "jina",
        "jina-embeddings-v4",
        2048,
        (128, 256, 512, 1024, 2048),
        "https://api.jina.ai/v1/embeddings",
        "JINA_API_KEY",
        32,
        32768,
        documentation="https://jina.ai/embeddings/",
    ),
}


class RetryableProviderError(RuntimeError):
    pass


class ProviderAdapter:
    def __init__(
        self,
        model,
        dimension,
        alias_epoch,
        role="query",
        representation="whole-message",
        authorize_live=False,
        transport=None,
        max_requests=32,
        max_token_budget=1_000_000,
        timeout=20.0,
        retries=2,
        max_cache_entries=256,
    ):
        self.capability = CAPABILITIES[model]
        if not alias_epoch:
            raise ValueError("Mutable aliases require an explicit run/version epoch")
        cap = self.capability
        if (
            not 1 <= dimension <= cap.maximum_width
            or cap.dimensions
            and dimension not in cap.dimensions
        ):
            raise ValueError("Unsupported provider output width")
        if role not in {"query", "document"} or representation not in {
            "whole-message",
            "marked-target",
            "contextual-chunk",
        }:
            raise ValueError("Unsupported input semantics")
        if (representation == "contextual-chunk") != cap.contextual_chunks:
            raise ValueError(
                "Contextual chunks require their dedicated provider capability"
            )
        if (
            max_requests < 1
            or max_token_budget < 1
            or timeout <= 0
            or not 0 <= retries <= 3
        ):
            raise ValueError("Invalid bounded request policy")
        self.dimension, self.alias_epoch, self.role, self.representation = (
            dimension,
            alias_epoch,
            role,
            representation,
        )
        self.authorize_live, self.transport = authorize_live, transport
        self.max_requests, self.max_token_budget, self.timeout, self.retries = (
            max_requests,
            max_token_budget,
            timeout,
            retries,
        )
        self.requests, self.reserved_tokens = 0, 0
        self.cache, self.max_cache_entries = {}, max_cache_entries
        self.receipts = []
        self._lock = asyncio.Lock()

    @property
    def identity(self):
        return "provider-space:" + digest(
            [
                asdict(self.capability),
                self.dimension,
                self.alias_epoch,
                self.role,
                self.representation,
            ]
        )

    def dry_run(self, texts, price_per_million=None):
        if self.capability.contextual_chunks and any(
            not isinstance(doc, list) or not doc for doc in texts
        ):
            raise ValueError("Explicit nonempty document/chunk lists are required")
        chunks = (
            [c for doc in texts for c in doc]
            if self.capability.contextual_chunks
            else texts
        )
        if not chunks or any(not isinstance(t, str) or not t for t in chunks):
            raise ValueError("Nonempty text inputs are required")
        if self.representation == "marked-target" and any(
            "<target>" not in t or "</target>" not in t for t in chunks
        ):
            raise ValueError(
                "Marked-target inputs must contain explicit target delimiters"
            )
        # UTF-8 bytes are deliberately conservative token-budget units, not an
        # assertion of the provider tokenizer or an exact billing estimate.
        units = [len(t.encode()) + 64 for t in chunks]
        if (
            max(units) > self.capability.max_input_tokens
            or self.capability.contextual_chunks
            and sum(units) > 32000
        ):
            raise ValueError(
                "Conservative input budget exceeded; automatic truncation is disabled"
            )
        return dict(
            model=self.capability.model,
            dimension=self.dimension,
            items=len(chunks),
            maximum_requests=math.ceil(len(texts) / self.capability.max_batch)
            * (self.retries + 1),
            conservative_token_units=sum(units),
            estimate_usd=None
            if price_per_million is None
            else sum(units) * price_per_million / 1e6,
            transmitted=False,
            empirical_status="NOT RUN",
            aliases_immutable=False,
        )

    def payload(self, texts):
        cap = self.capability
        if cap.provider == "google":
            prefix = (
                "task: search result | query: "
                if self.role == "query"
                else "title: none | text: "
            )
            return dict(
                content={"parts": [{"text": prefix + texts[0]}]},
                output_dimensionality=self.dimension,
            )
        if cap.provider == "cohere":
            return dict(
                model=cap.model,
                inputs=[{"content": [{"type": "text", "text": t}]} for t in texts],
                input_type="search_query"
                if self.role == "query"
                else "search_document",
                embedding_types=["float"],
                output_dimension=self.dimension,
                truncate="NONE",
            )
        if cap.provider == "voyage":
            return dict(
                model=cap.model,
                **(
                    {"inputs": texts, "enable_auto_chunk": False}
                    if cap.contextual_chunks
                    else {"input": texts, "truncation": False}
                ),
                input_type=self.role,
                output_dimension=self.dimension,
                output_dtype="float",
            )
        result = dict(
            model=cap.model,
            input=texts,
            dimensions=self.dimension,
            encoding_format="float",
        )
        if cap.provider == "jina":
            result.update(
                task="retrieval.query" if self.role == "query" else "retrieval.passage",
                normalized=True,
                truncate=False,
            )
        return result

    def parse(self, response, texts):
        cap = self.capability
        if response.get("model", cap.model) != cap.model:
            raise ValueError("Provider returned an unexpected model identifier")
        expected = len(texts)
        if cap.contextual_chunks:
            docs = response["data"]
            if sorted(d["index"] for d in docs) != list(range(expected)):
                raise ValueError("Contextual document index mismatch")
            rows = []
            for doc in sorted(docs, key=lambda d: d["index"]):
                chunks = doc["data"]
                count = len(texts[doc["index"]])
                if sorted(c["index"] for c in chunks) != list(range(count)):
                    raise ValueError(
                        "Provider changed the explicitly supplied chunk boundaries"
                    )
                for chunk in sorted(chunks, key=lambda c: c["index"]):
                    if (
                        "text" in chunk
                        and chunk["text"] != texts[doc["index"]][chunk["index"]]
                    ):
                        raise ValueError("Provider changed chunk text")
                    rows.append(chunk["embedding"])
            expected = sum(map(len, texts))
        elif cap.provider == "google":
            rows = [response["embedding"]["values"]]
        elif cap.provider == "cohere":
            rows = response["embeddings"]["float"]
        else:
            entries = response["data"]
            if sorted(e["index"] for e in entries) != list(range(expected)):
                raise ValueError("Missing, duplicate or invalid output indices")
            rows = [r["embedding"] for r in sorted(entries, key=lambda r: r["index"])]
        array = np.asarray(rows, dtype=np.float32)
        if array.shape != (expected, self.dimension) or not np.isfinite(array).all():
            raise ValueError("Provider returned incompatible vectors")
        return array

    async def _live(self, payload):
        if not self.authorize_live:
            raise PermissionError(
                "Live transmission and API spending are not authorized"
            )
        import httpx

        key = os.environ.get(self.capability.key_environment)
        if not key:
            raise ValueError("Configured credential environment variable is absent")
        headers = {"Content-Type": "application/json"}
        headers[
            "x-goog-api-key"
            if self.capability.provider == "google"
            else "Authorization"
        ] = key if self.capability.provider == "google" else "Bearer " + key
        async with httpx.AsyncClient(
            timeout=self.timeout, follow_redirects=False
        ) as client:
            response = await client.post(
                self.capability.endpoint, headers=headers, json=payload
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                raise RetryableProviderError(
                    "Retryable provider status " + str(response.status_code)
                )
            if response.status_code != 200:
                raise RuntimeError(
                    "Provider request failed with status " + str(response.status_code)
                )
            return response.json()

    async def encode(self, texts):
        self.dry_run(texts)
        if self.transport is None and not self.authorize_live:
            raise PermissionError(
                "Live transmission and API spending are not authorized"
            )
        if self.capability.contextual_chunks and any(
            not isinstance(doc, list) for doc in texts
        ):
            raise ValueError(
                "Contextual inputs must preserve explicit document/chunk lists"
            )
        outputs = []
        for offset in range(0, len(texts), self.capability.max_batch):
            batch = texts[offset : offset + self.capability.max_batch]
            key = digest([self.identity, batch])
            if key in self.cache:
                outputs.append(self.cache[key].copy())
                continue
            units = self.dry_run(batch)["conservative_token_units"]
            for attempt in range(self.retries + 1):
                async with self._lock:
                    if (
                        self.requests >= self.max_requests
                        or self.reserved_tokens + units > self.max_token_budget
                    ):
                        raise RuntimeError("Provider request/token quota exhausted")
                    self.requests += 1
                    self.reserved_tokens += units
                try:
                    response = await asyncio.wait_for(
                        (self.transport or self._live)(self.payload(batch)),
                        timeout=self.timeout,
                    )
                    array = self.parse(response, batch)
                    break
                except RetryableProviderError:
                    if attempt == self.retries:
                        raise
                    await asyncio.sleep(0.1 * 2**attempt)
            self.receipts.append(
                dict(
                    identity=self.identity,
                    input_hash=key,
                    items=len(array),
                    dimension=self.dimension,
                    reported_model=response.get("model"),
                    immutable_version_attested=False,
                    mocked=self.transport is not None,
                )
            )
            if self.max_cache_entries > 0:
                if len(self.cache) >= self.max_cache_entries:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = array.copy()
            outputs.append(array)
        return np.concatenate(outputs)
