"""Local candidate compatibility with explicit occurrence, model and cost contracts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from .contracts import UNKNOWN, digest


@dataclass(frozen=True)
class Candidate:
    concept_id: str
    definition: str
    examples: tuple = ()
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.concept_id or self.concept_id == UNKNOWN or not self.definition:
            raise ValueError("A candidate needs a known stable ID and definition")
        if any(
            not x.get("text") or not x.get("observation_id") or not x.get("source")
            for x in self.examples
        ):
            raise ValueError(
                "Candidate examples require text and source observation provenance"
            )
        digest(asdict(self))


@dataclass(frozen=True)
class CandidateRequest:
    observation_id: str
    context: str
    start: int
    end: int
    surface: str
    candidate: Candidate

    def __post_init__(self):
        if (
            not self.observation_id
            or not isinstance(self.context, str)
            or isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or not 0 <= self.start < self.end <= len(self.context)
            or self.context[self.start : self.end] != self.surface
        ):
            raise ValueError("Exact half-open Unicode occurrence offsets are required")

    @property
    def input_hash(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class CandidateScore:
    observation_id: str
    concept_id: str
    scorer_id: str
    input_hash: str
    compatibility: float | None
    contradiction: float | None = None
    neutral: float | None = None
    truncated: bool = False
    cost: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if any(
            not x
            for x in (
                self.observation_id,
                self.concept_id,
                self.scorer_id,
                self.input_hash,
            )
        ):
            raise ValueError("Scoring provenance is required")
        if self.compatibility is None and not self.truncated:
            raise ValueError("Missing compatibility must be an explicit failed input")
        if self.truncated and self.compatibility is not None:
            raise ValueError(
                "Over-budget inputs may not silently supply partial-context scores"
            )
        if any(
            x is not None and not math.isfinite(x)
            for x in (self.compatibility, self.contradiction, self.neutral)
        ):
            raise ValueError("Candidate scores must be finite")


class CandidateEvidenceScorer(Protocol):
    @property
    def scorer_id(self) -> str: ...
    def capabilities(self) -> dict: ...
    def score_batch(self, requests: list[CandidateRequest]) -> list[CandidateScore]: ...


class LocalCandidateScorer:
    """Pinned classifier; local loading only. Logits are not calibrated evidence."""

    def __init__(
        self,
        path,
        template="json",
        kind="relevance",
        batch_size=16,
        max_tokens=512,
        threads=4,
        inference_deadline=None,
        heartbeat=None,
        cache_size=4096,
    ):
        if template not in {"json", "meaning"} or kind not in {"relevance", "nli"}:
            raise ValueError("Unknown candidate scorer contract")
        if min(batch_size, max_tokens, threads) < 1 or cache_size < 0:
            raise ValueError("Invalid candidate scoring resource budget")
        if inference_deadline is not None and not math.isfinite(inference_deadline):
            raise ValueError("Deadline must be a finite UTC epoch")
        self.path = str(Path(path).resolve())
        self.lock = json.loads((Path(path) / "asset-lock.json").read_text())
        if not self.lock.get("revision") or not self.lock.get("model_id"):
            raise ValueError("Model ID and pinned revision are required")
        self.template, self.kind = template, kind
        self.batch_size, self.max_tokens, self.threads = batch_size, max_tokens, threads
        self.inference_deadline, self.heartbeat = inference_deadline, heartbeat
        self.cache_size, self.cache = cache_size, OrderedDict()
        self.model = self.tokenizer = None
        self.forward_passes = self.tokens = 0

    def capabilities(self):
        return dict(
            backend="local-sequence-classifier",
            model_id=self.lock["model_id"],
            revision=self.lock["revision"],
            asset_hash=digest(self.lock["files"]),
            template=self.template,
            kind=self.kind,
            max_tokens=self.max_tokens,
            offsets="half-open Unicode code points",
            context_access="bidirectional-pair",
            output="raw compatibility logits; not posterior, likelihood ratio or truth",
            nli_labels=(
                ["contradiction", "entailment", "neutral"]
                if self.kind == "nli"
                else None
            ),
            precision="float32",
            remote_code=False,
            downloads=False,
            optional_examples="explicit provenance-tagged input only",
        )

    @property
    def scorer_id(self):
        return "candidate-scorer:" + digest(self.capabilities())

    def _check(self):
        if (
            self.inference_deadline is not None
            and time.time() >= self.inference_deadline
        ):
            raise TimeoutError("Candidate inference absolute deadline")
        if self.heartbeat:
            lease = json.loads(Path(self.heartbeat).read_text())
            if not lease.get("healthy") or time.time() - lease["epoch"] > 5:
                raise TimeoutError(
                    "Candidate resource supervisor lease unavailable or stale"
                )

    def _load(self):
        self._check()
        if self.model is not None:
            return
        for item in self.lock["files"]:
            path = Path(self.path) / item["name"]
            if not path.resolve().is_relative_to(Path(self.path)):
                raise ValueError("Invalid model asset path")
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != item["sha256"]:
                raise ValueError("Candidate asset checksum mismatch")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(self.threads)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float32,
        ).eval()
        if self.model.config.num_labels != (3 if self.kind == "nli" else 1):
            raise ValueError(
                "Classifier output shape differs from its declared contract"
            )
        self._check()

    def carrier(self, request):
        context = json.dumps(
            dict(
                context=request.context,
                occurrence=dict(
                    start=request.start, end=request.end, text=request.surface
                ),
            ),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        meaning = json.dumps(
            dict(
                definition=request.candidate.definition,
                examples=list(request.candidate.examples),
            ),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if self.template == "meaning":
            meaning = "The specified occurrence has this meaning: " + meaning
        return context, meaning

    def score_batch(self, requests):
        self._check()
        if not requests:
            return []
        if any(not isinstance(r, CandidateRequest) for r in requests):
            raise TypeError("CandidateRequest records are required")
        self._load()
        import torch

        results, pending = {}, {}
        for r in requests:
            key = digest([self.scorer_id, r.input_hash])
            if key in self.cache:
                old = self.cache[key]
                results[key] = CandidateScore(
                    **{
                        **asdict(old),
                        "cost": {"cache_hit": True, "forward_calls": 0, "tokens": 0},
                    }
                )
                self.cache.move_to_end(key)
            else:
                pending[key] = r
        entries = list(pending.items())
        for begin in range(0, len(entries), self.batch_size):
            self._check()
            batch = entries[begin : begin + self.batch_size]
            pairs = [self.carrier(r) for _, r in batch]
            encoded = self.tokenizer(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                padding=False,
                truncation=False,
            )
            valid = [
                i
                for i, ids in enumerate(encoded["input_ids"])
                if len(ids) <= self.max_tokens
            ]
            for i, (key, r) in enumerate(batch):
                if i not in valid:
                    results[key] = CandidateScore(
                        r.observation_id,
                        r.candidate.concept_id,
                        self.scorer_id,
                        r.input_hash,
                        None,
                        truncated=True,
                        cost={
                            "tokens": len(encoded["input_ids"][i]),
                            "forward_calls": 0,
                        },
                        provenance={
                            "reason": "context and candidate exceed token budget; no truncation performed"
                        },
                    )
            if not valid:
                continue
            tensors = self.tokenizer.pad(
                [{k: v[i] for k, v in encoded.items()} for i in valid],
                padding=True,
                return_tensors="pt",
            )
            self._check()
            started = time.perf_counter()
            with torch.inference_mode():
                values = self.model(**tensors).logits.detach().cpu().double().numpy()
            seconds = time.perf_counter() - started
            self.forward_passes += 1
            self.tokens += sum(len(encoded["input_ids"][i]) for i in valid)
            for i, value in zip(valid, values):
                key, r = batch[i]
                results[key] = CandidateScore(
                    r.observation_id,
                    r.candidate.concept_id,
                    self.scorer_id,
                    r.input_hash,
                    (
                        float(value[1] - value[0])
                        if self.kind == "nli"
                        else float(value[0])
                    ),
                    float(value[0]) if self.kind == "nli" else None,
                    float(value[2]) if self.kind == "nli" else None,
                    cost={
                        "tokens": len(encoded["input_ids"][i]),
                        "batch_forward_seconds": seconds,
                        "shared_batch_size": len(valid),
                        "forward_calls_fraction": 1 / len(valid),
                        "cache_hit": False,
                    },
                    provenance={
                        "raw_logits": value.tolist(),
                        "context_and_definition_are_data": True,
                    },
                )
            for key, _ in batch:
                self.cache[key] = copy.deepcopy(results[key])
                self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return [
            copy.deepcopy(results[digest([self.scorer_id, r.input_hash])])
            for r in requests
        ]


def posterior_to_evidence(posterior, fitted_prior, floor=1e-12):
    """Bayes ratio relative to an explicit fitted prior; includes unknown mass."""
    if (
        set(posterior) != set(fitted_prior)
        or UNKNOWN not in posterior
        or not 0 < floor < 1
    ):
        raise ValueError(
            "Posterior and fitted prior require identical candidates including unknown"
        )
    for distribution in (posterior, fitted_prior):
        if not all(
            math.isfinite(x) and 0 <= x <= 1 for x in distribution.values()
        ) or not math.isclose(sum(distribution.values()), 1, abs_tol=1e-9):
            raise ValueError("Finite normalized distributions are required")
    if any(v <= 0 for v in fitted_prior.values()):
        raise ValueError("Every candidate must have positive fitted prior support")
    return {k: max(floor, float(v)) / fitted_prior[k] for k, v in posterior.items()}
