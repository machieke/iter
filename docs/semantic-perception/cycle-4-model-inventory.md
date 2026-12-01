# Cycle 4 model and provider inventory

Verified against pinned checkpoint metadata and official documentation on
2026-12-01. Output width and hidden width are separate fields. A catalog entry is
not an executed experiment; the package matrix records actual completion.

| Local checkpoint | Hidden / output width | Intended pooling | Architecture / instructions | MRL | License |
|---|---:|---|---|---|---|
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 1024 / 1024 | Last active token | Causal decoder; Instruct/Query prefix for retrieval queries | Documented 32–1024 output dimensions | Apache 2.0 |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | 1024 / 1024 | CLS dense output | Bidirectional XLM-R; no retrieval instruction required | Not documented; arbitrary span truncation is not MRL | MIT |
| [mxbai-embed-large-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) | 1024 / 1024 | CLS | Bidirectional BERT; documented search-query prefix | Documented final-output truncation, including 512D example | Apache 2.0 |
| [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | 2560 / 2560 | Last active token | Causal decoder; same instruction convention | Documented 32–2560 | Apache 2.0 |
| [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 4096 / 4096 | Last active token | Causal decoder; conditional larger resource tier | Documented 32–4096 | Apache 2.0 |
| [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 1024 / 1024 | Attention-masked mean | Bidirectional XLM-R; query/passage prefixes | Not established for this checkpoint | MIT |
| [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4) | 2048 / 2048 | Task-specific dense output / separate late interaction path | Custom implementation requires review before execution | Documented final-output dimension control | Qwen Research License, noncommercial |
| [voyage-4-nano](https://huggingface.co/voyageai/voyage-4-nano) | **1024 / 2048** | Custom pooling and output projection | Custom bidirectional Qwen implementation requires review | Documented 256/512/1024/2048 output dimensions | Apache 2.0 |

Exact revisions and asset names are in
[cycle4-models.json](../../experiments/semantic/cycle4-models.json). Downloaded
assets have local SHA256 locks. The runtime verifies these locks, refuses remote
code and implicit downloads, and loads only the declared float32 identity-projection
path. BGE's official checkpoint uses a PyTorch weight file, loaded with
`weights_only=True`; the other executed checkpoints use safetensors. No
quantized result is substituted for native inference.

The three mandatory 1024D checkpoints come from separate training families.
Qwen 0.6B/4B/8B are related variants. BGE and E5 share an architecture family;
different names alone do not establish training independence. Voyage explicitly
designs compatible spaces, so its compatibility comparison is a positive control,
not evidence of an independently emerging universal space.

## Optional API contracts: empirical status NOT RUN

All live adapters default to disabled. The tests use injected mock transports;
they do not establish access, server-side behavior, service availability, latency
or embedding quality. No corpus text was transmitted and actual API spend is $0.

| Provider / model | Maximum output | Contract details and primary documentation |
|---|---:|---|
| OpenAI `text-embedding-3-small` / `text-embedding-3-large` | 1536 / 3072 | Float output and explicit `dimensions`; [embeddings guide](https://developers.openai.com/api/docs/guides/embeddings) |
| Google `gemini-embedding-2` | 3072 | Explicit output dimensionality; prompt task conventions; **no `task_type` parameter**; one text per request because multiple inputs can aggregate; [embeddings documentation](https://aistudio.google.com/docs/embeddings) |
| Cohere `embed-v5.0-pro` / `embed-v5.0-fast` | 2048 | v2 content inputs, retrieval input type, explicit dimension and no automatic truncation; [model guide](https://docs.cohere.com/docs/cohere-embed), [v2 API](https://docs.cohere.com/v2/reference/embed) |
| Voyage `voyage-4` | 2048 | Query/document input type, float output, 256/512/1024/2048 dimensions; [embeddings documentation](https://docs.voyageai.com/docs/embeddings) |
| Voyage `voyage-context-4` | 2048 | Nested document/chunk arrays, manual boundaries and automatic chunking disabled; [contextual chunk documentation](https://docs.voyageai.com/docs/contextualized-chunk-embeddings) |
| Jina `jina-embeddings-v4` | 2048 | Dense query/passage tasks and explicit dimensions; distinct from multi-vector late interaction; [model and licensing documentation](https://jina.ai/embeddings/) |

Provider aliases are mutable. A run epoch, requested and returned width, and any
reported model name enter validation; no adapter claims immutable version
attestation when the service omits it. Credentials are read only from explicit
environment variables after live authorization. Batching, retries, quotas,
timeouts, cancellation and cache size are bounded. Receipts contain metadata,
not input text or credentials. Contextual chunk parsing checks indices and,
when returned, exact text boundaries. Whole-message and marked-target API outputs
are never called true late chunking.

`ProviderAdapter.dry_run()` counts UTF-8 bytes plus a per-input allowance as
conservative budget units, not exact billed tokens. Supply a contemporaneous
provider quote per million tokens to obtain an explicit scenario cost. No live
price or exact token count is inferred from this upper-bound calculation.

## Representation interpretation

Native token-span pooling retains the original hidden width. Correctly instructed
final embeddings and marked-target final embeddings have their own contracts.
MRL applies only to documented final outputs, not intermediate token states.
Qwen's causal target state cannot incorporate later text; suffix, target-position
and marked-target-at-end diagnostics test this directly. Padding uses invariant
token positions, last-token pooling chooses the last active token, and offsets
must cover every non-space character in a multiword target. Over-budget contexts
raise an error rather than silently truncating.

[Late Chunking](https://arxiv.org/abs/2409.04701) concerns contextual token
representations before chunk pooling. [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
motivates transformation experiments, but its activation-transfer setting differs
from this project's source-only retrieval into an independent concept inventory.
