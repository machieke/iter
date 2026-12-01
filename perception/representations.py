"""Opt-in exact encoder contracts and mathematically distinct context changes."""

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .contracts import ContextualEmbedding, SemanticSpace, digest


@dataclass(frozen=True)
class RepresentationContract:
    model_id: str
    revision: str
    tokenizer_hash: str
    hidden_width: int
    output_width: int
    layer: int
    pooling: str
    representation: str = "native-span"
    instruction: str = ""
    precision: str = "float32"
    normalization: str = "none"
    projection: str = "identity"
    causal: bool = False
    reference_id: str = "none"

    def __post_init__(self):
        if (
            not self.revision
            or not self.tokenizer_hash
            or min(self.hidden_width, self.output_width, self.layer) < 1
        ):
            raise ValueError("An exact versioned representation is required")
        if self.pooling not in {
            "mean",
            "first",
            "last",
            "cls",
            "sentence-mean",
            "last-token",
        }:
            raise ValueError("Unsupported pooling")
        if self.representation not in {
            "native-span",
            "intended-output",
            "marked-target",
            "residual",
            "displacement",
            "contextual-chunk",
        }:
            raise ValueError("Unsupported representation type")
        if self.normalization not in {
            "none",
            "l2",
            "before-subtraction",
            "after-subtraction",
        }:
            raise ValueError("Unsupported normalization")
        if (
            self.representation in {"residual", "displacement"}
            and self.reference_id == "none"
        ):
            raise ValueError("Differences require a reference/transition contract")

    @property
    def space(self):
        return SemanticSpace(
            self.model_id,
            self.revision,
            str(self.layer),
            self.pooling,
            self.output_width,
            self.normalization,
            "contract-v2:" + digest(asdict(self)),
        )


def unit(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def context_difference(current, reference, normalization="none", zero_tolerance=1e-8):
    a, b = np.asarray(current), np.asarray(reference)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Paired finite representations are required")
    if normalization == "before-subtraction":
        a, b = unit(a), unit(b)
    elif normalization not in {"none", "after-subtraction"}:
        raise ValueError("Unknown subtraction normalization")
    delta = a - b
    valid = np.linalg.norm(delta, axis=-1) > zero_tolerance
    if normalization == "after-subtraction":
        delta = unit(delta)
    return np.where(np.expand_dims(valid, -1), delta, 0), valid


def apply_difference(transform, delta, source_space_id):
    if transform.source_space_id != source_space_id:
        raise ValueError("Difference source space mismatch")
    value = np.asarray(delta)
    if value.shape[-1] != transform.source_dimension or not np.isfinite(value).all():
        raise ValueError("Invalid difference vector")
    linear, _ = transform.affine()
    return value @ linear


class LocalEmbeddingEncoder:
    """Native library model, explicit local assets, no downloads or remote code."""

    def __init__(
        self,
        path,
        contract,
        threads=4,
        max_tokens=512,
        batch_size=8,
        early_exit=False,
        inference_deadline=None,
    ):
        self.path = path
        self.contract = (
            RepresentationContract(**contract)
            if isinstance(contract, dict)
            else contract
        )
        if self.contract.representation not in {
            "native-span",
            "intended-output",
            "marked-target",
        }:
            raise ValueError("This adapter encodes absolute local representations only")
        if self.contract.normalization not in {"none", "l2"}:
            raise ValueError(
                "Subtraction normalization belongs to a difference representation"
            )
        self.threads, self.max_tokens, self.batch_size = threads, max_tokens, batch_size
        self.early_exit = early_exit
        if inference_deadline is not None and not np.isfinite(inference_deadline):
            raise ValueError("Inference deadline must be a finite epoch time")
        self.inference_deadline = inference_deadline
        self._complete_layers = None
        self._complete_norm = None
        self.model, self.tokenizer = None, None
        self.forward_passes, self.tokens = 0, 0

    def capabilities(self):
        return {
            "backend": "local-embedding",
            "space_id": self.contract.space.space_id,
            "representation": self.contract.representation,
            "causal": self.contract.causal,
            "downloads": False,
            "remote_code": False,
            "precision": self.contract.precision,
        }

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.contract.precision != "float32":
            raise ValueError("Only the validated float32 path is supported")
        lock_path = Path(self.path) / "asset-lock.json"
        if not lock_path.is_file():
            raise ValueError("Local encoder requires a verified asset lock")
        lock = json.loads(lock_path.read_text())
        if any(
            lock["spec"][key] != getattr(self.contract, key)
            for key in ("model_id", "revision")
        ):
            raise ValueError("Checkpoint identity differs from contract")
        tokenizer_files = [
            f
            for f in lock["files"]
            if any(k in f["name"] for k in ("token", "vocab", "merges"))
        ]
        if digest(tokenizer_files) != self.contract.tokenizer_hash:
            raise ValueError("Tokenizer identity differs from contract")
        for asset in lock["files"]:
            path = Path(self.path) / asset["name"]
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            if checksum != asset["sha256"]:
                raise ValueError("Local checkpoint asset checksum mismatch")
        torch.set_num_threads(self.threads)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        if not self.tokenizer.is_fast:
            raise ValueError("Exact offsets require a fast tokenizer")
        model_type = json.loads((Path(self.path) / "config.json").read_text())[
            "model_type"
        ]
        self.model = AutoModel.from_pretrained(
            self.path,
            local_files_only=True,
            trust_remote_code=False,
            weights_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager" if model_type == "mpnet" else "sdpa",
        ).eval()
        if self.model.config.hidden_size != self.contract.hidden_width:
            raise ValueError("Checkpoint hidden width differs from contract")
        if (
            self.contract.output_width != self.contract.hidden_width
            or self.contract.projection != "identity"
        ):
            raise ValueError("An output projection requires its own validated adapter")

    def _check_deadline(self):
        if (
            self.inference_deadline is not None
            and time.time() >= self.inference_deadline
        ):
            raise TimeoutError("Absolute inference deadline; no new model forward")

    def encode_records(self, records, views=None, role="query"):
        """Return [view, observation, width], preserving input ordering and offsets."""
        import torch

        self._check_deadline()
        self._load()
        if role not in {"query", "document"}:
            raise ValueError("Embedding role must be query or document")
        views = views or [(self.contract.layer, self.contract.pooling)]
        if self.early_exit:
            if self.model.config.model_type not in {
                "bert",
                "roberta",
                "xlm-roberta",
                "mpnet",
                "qwen3",
            }:
                raise ValueError(
                    "Early exit requires a supported checkpoint family and explicit parity verification"
                )
            owner, attribute = (
                (self.model, "layers")
                if self.model.config.model_type == "qwen3"
                else (self.model.encoder, "layer")
            )
            if self._complete_layers is None:
                self._complete_layers = getattr(owner, attribute)
            needed = max(layer for layer, _ in views)
            if not 1 <= needed <= len(self._complete_layers):
                raise ValueError("Requested layer is outside the checkpoint")
            setattr(owner, attribute, self._complete_layers[:needed])
            if self.model.config.model_type == "qwen3":
                if self._complete_norm is None:
                    self._complete_norm = self.model.norm
                # Full-forward intermediate states precede the final RMSNorm.
                # Truncating the layer list alone would normalize the wrong layer.
                self.model.norm = (
                    torch.nn.Identity()
                    if needed < len(self._complete_layers)
                    else self._complete_norm
                )
        elif self._complete_layers is not None:
            owner, attribute = (
                (self.model, "layers")
                if self.model.config.model_type == "qwen3"
                else (self.model.encoder, "layer")
            )
            setattr(owner, attribute, self._complete_layers)
            if self._complete_norm is not None:
                self.model.norm = self._complete_norm
        result = np.empty(
            (len(views), len(records), self.contract.output_width), dtype=np.float32
        )
        grouped = defaultdict(list)
        for index, row in enumerate(records):
            text, left, right = row["text"], row["start"], row["end"]
            if not 0 <= left < right <= len(text):
                raise ValueError("Invalid source character span")
            if self.contract.representation == "marked-target":
                text = text + "\nTarget: <target>" + text[left:right] + "</target>"
                left = text.rfind("<target>") + len("<target>")
                right = text.rfind("</target>")
            prefix = self.contract.instruction if role == "query" else ""
            grouped[prefix + text].append(
                (index, left + len(prefix), right + len(prefix))
            )
        ordered = sorted(grouped, key=lambda text: (len(text), text))
        for start in range(0, len(ordered), self.batch_size):
            self._check_deadline()
            texts = ordered[start : start + self.batch_size]
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=False,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = inputs.pop("offset_mapping").numpy()
            mask = inputs["attention_mask"]
            # Keep token positions invariant when callers choose left padding.
            # XLM-R numbers real tokens above its padding index; BERT and Qwen
            # number them from zero. Do not shift actual token positions with pads.
            if self.model.config.model_type in {"xlm-roberta", "roberta", "mpnet"}:
                inputs["position_ids"] = (
                    mask.cumsum(-1) * mask + self.model.config.pad_token_id
                )
            else:
                inputs["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)
            if inputs["input_ids"].shape[1] > self.max_tokens:
                raise ValueError("Context exceeds token budget; no implicit truncation")
            self._check_deadline()
            self.tokens += int(mask.sum())
            self.forward_passes += 1
            with torch.inference_mode():
                forward_options = (
                    {}
                    if self.model.config.model_type == "mpnet"
                    else {"use_cache": False}
                )
                output = self.model(
                    **inputs, output_hidden_states=True, **forward_options
                )
            for b, text in enumerate(texts):
                for index, left, right in grouped[text]:
                    selected = [
                        i
                        for i, (a, z) in enumerate(offsets[b])
                        if z > a and a < right and z > left and mask[b, i]
                    ]
                    if not selected or any(
                        not text[p].isspace()
                        and not any(
                            offsets[b, i, 0] <= p < offsets[b, i, 1] for i in selected
                        )
                        for p in range(left, right)
                    ):
                        raise ValueError(
                            "Tokenizer does not cover the complete target span"
                        )
                    for v, (layer, pool) in enumerate(views):
                        hidden = output.hidden_states[layer][b]
                        if pool == "mean":
                            vector = hidden[selected].mean(0)
                        elif pool == "first":
                            vector = hidden[selected[0]]
                        elif pool == "last":
                            vector = hidden[selected[-1]]
                        elif pool == "cls":
                            vector = hidden[torch.nonzero(mask[b], as_tuple=True)[0][0]]
                        elif pool == "last-token":
                            vector = hidden[
                                torch.nonzero(mask[b], as_tuple=True)[0][-1]
                            ]
                        elif pool == "sentence-mean":
                            vector = hidden[mask[b].bool()].mean(0)
                        else:
                            raise ValueError("Unknown pooling")
                        result[v, index] = vector.float().numpy()
        if self.contract.normalization == "l2":
            result = unit(result)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model output")
        return result

    def encode_spans(self, context, spans):
        rows = []
        for span in spans:
            start, end = context.locate(
                span.message_id, span.start_offset, span.end_offset
            )
            rows.append(dict(text=context.text, start=start, end=end))
        vectors = self.encode_records(rows)[0]
        observations = context.provenance.get("observation_ids", context.message_ids)
        return [
            ContextualEmbedding(
                "embedding:"
                + digest(
                    [self.contract.space.space_id, context.context_id, span.span_id]
                ),
                span.span_id,
                self.contract.space,
                vector.tolist(),
                context.context_id,
                {
                    "observation_ids": observations,
                    "representation_contract": asdict(self.contract),
                    "independent_evidence": False,
                },
            )
            for span, vector in zip(spans, vectors)
        ]
