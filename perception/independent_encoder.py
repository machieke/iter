"""Independent bidirectional encoder under an exact separate contextual contract."""

import hashlib
import json

import numpy as np

from .concept_memory import ViewContract
from .late_chunking import ContextEncoder


class IndependentEncoder(ContextEncoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        carrier = "bidirectional-context-window512-overlap64-tokenizer:d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66-bert-absolute-position"
        self.contracts = {
            pool: ViewContract(
                "mixedbread-ai/mxbai-embed-large-v1",
                "b33106f585b9ce46904ad7443a3b52b7a63e231c",
                "24",
                pool,
                carrier,
                "l2",
                1024,
                "float32",
            )
            for pool in self.contracts
        }

    def load(self):
        if self.model is not None:
            return
        self.check()
        import torch
        from transformers import AutoModel, AutoTokenizer

        lock = json.loads((self.path / "asset-lock.json").read_text())
        if (
            lock["spec"]["model_id"] != self.contracts["mean-prefix"].model
            or lock["spec"]["revision"] != self.contracts["mean-prefix"].revision
        ):
            raise ValueError("Independent checkpoint identity mismatch")
        for asset in lock["files"]:
            with (self.path / asset["name"]).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != asset["sha256"]:
                    raise ValueError("Independent checkpoint checksum mismatch")
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.tokenizer.bos_token = self.tokenizer.cls_token
        self.tokenizer.eos_token = self.tokenizer.sep_token
        self.model = AutoModel.from_pretrained(
            self.path,
            local_files_only=True,
            trust_remote_code=False,
            weights_only=True,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        ).eval()
        if (
            not self.tokenizer.is_fast
            or self.model.config.is_decoder
            or self.model.config.model_type != "bert"
            or self.model.config.num_hidden_layers != 24
            or self.model.config.hidden_size != 1024
        ):
            raise ValueError("Locked independent bidirectional model required")
        self.check()

    def forward(self, sequences, budget=None, *, left_padding=False, pad_to=None):
        import torch

        self.check(budget)
        maximum = max(map(len, sequences)) if pad_to is None else pad_to
        if maximum > 512 or any(len(s) > maximum for s in sequences):
            raise ValueError("Explicit input window exceeded")
        ids = torch.full(
            (len(sequences), maximum), self.tokenizer.pad_token_id, dtype=torch.long
        )
        mask = torch.zeros_like(ids)
        starts = []
        for i, sequence in enumerate(sequences):
            start = maximum - len(sequence) if left_padding else 0
            starts.append(start)
            ids[i, start : start + len(sequence)] = torch.tensor(sequence)
            mask[i, start : start + len(sequence)] = 1
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        self.forward_calls += 1
        self.encoded_sequences += len(sequences)
        self.tokens += int(mask.sum())
        with torch.inference_mode():
            hidden = (
                self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    use_cache=False,
                )
                .last_hidden_state.cpu()
                .numpy()
            )
        self.check(budget)
        return [
            hidden[i, start : start + len(s)].copy()
            for i, (start, s) in enumerate(zip(starts, sequences))
        ]
