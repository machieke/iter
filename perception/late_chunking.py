"""True bidirectional contextual token pooling, with immutable typed vector views."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .atomspace import identity
from .concept_memory import ViewContract


class ContextEncoder:
    def __init__(
        self,
        path,
        output,
        resource_root,
        *,
        max_tokens=512,
        overlap=64,
        verification=False,
    ):
        if max_tokens != 512 or overlap != 64:
            raise ValueError(
                "Only the locked 512-token/64-overlap contract is admitted"
            )
        self.path, self.output, self.resource_root = (
            Path(path),
            Path(output),
            Path(resource_root),
        )
        self.output.mkdir(parents=True, exist_ok=True)
        self.max_tokens, self.overlap, self.verification = (
            max_tokens,
            overlap,
            verification,
        )
        self.model, self.tokenizer = None, None
        self.forward_calls = self.encoded_sequences = self.tokens = 0
        self.contracts = {
            pool: ViewContract(
                "BAAI/bge-m3",
                "5617a9f61b028005a4858fdac845db406aefb181",
                "24",
                pool,
                "bidirectional-context-window512-overlap64-tokenizer:21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
                "l2-after-pooling",
                1024,
                "float32",
            )
            for pool in ("mean-prefix", "head-token", "fixed-center-attention")
        }

    def check(self, budget=None):
        # Reuse the audited supervisor; its legacy variable name identifies this job's lease.
        from experiments.semantic.cycle8_resources import check_lease

        check_lease(self.resource_root, verification=self.verification)
        if budget is not None:
            budget.check()

    def load(self):
        if self.model is not None:
            return
        self.check()
        import torch
        from transformers import AutoModel, AutoTokenizer

        lock = json.loads((self.path / "asset-lock.json").read_text())
        contract = self.contracts["mean-prefix"]
        if (
            lock["spec"]["model_id"] != contract.model
            or lock["spec"]["revision"] != contract.revision
        ):
            raise ValueError("Checkpoint identity mismatch")
        for asset in lock["files"]:
            with (self.path / asset["name"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
                    raise ValueError("Model asset checksum mismatch")
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_fast=True
        )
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
            or self.model.config.model_type != "xlm-roberta"
        ):
            raise ValueError("Locked bidirectional fast-tokenizer model required")
        if (
            self.model.config.num_hidden_layers != 24
            or self.model.config.hidden_size != 1024
        ):
            raise ValueError("Layer/width identity mismatch")
        self.check()

    def forward(self, sequences, budget=None, *, left_padding=False, pad_to=None):
        import torch

        self.check(budget)
        maximum = max(map(len, sequences)) if pad_to is None else pad_to
        if maximum > self.max_tokens or any(len(s) > maximum for s in sequences):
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
        positions = mask.cumsum(-1) * mask + self.model.config.pad_token_id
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
            hidden[i, start : start + len(sequence)].copy()
            for i, (start, sequence) in enumerate(zip(starts, sequences))
        ]

    @staticmethod
    def normalize(vector):
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Invalid pooled vector")
        return (vector / norm).astype(np.float32)

    def encode(self, text, rows, budget=None):
        started = time.perf_counter()
        self.load()
        before = (self.forward_calls, self.encoded_sequences, self.tokens)
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        size = self.max_tokens - 2
        windows = []
        for start in range(0, len(ids), size - self.overlap):
            end = min(len(ids), start + size)
            sequence = [
                self.tokenizer.bos_token_id,
                *ids[start:end],
                self.tokenizer.eos_token_id,
            ]
            states = self.forward([sequence], budget)[0][1:-1].astype(np.float64)
            prefix = np.concatenate(
                [np.zeros((1, 1024)), np.cumsum(states, axis=0)], axis=0
            )
            windows.append((start, end, states, prefix))
            if end == len(ids):
                break
        outputs, details = {pool: [] for pool in self.contracts}, []
        for row in rows:
            selected = [
                i
                for i, (a, b) in enumerate(offsets)
                if b > a and any(a < z and b > x for x, z in row["components"])
            ]
            if not selected or any(
                not text[p].isspace()
                and not any(offsets[i][0] <= p < offsets[i][1] for i in selected)
                for a, b in row["components"]
                for p in range(a, b)
            ):
                raise ValueError(
                    "Tokenizer does not cover every non-whitespace source character"
                )
            covers = [
                (min(selected[0] - a, b - 1 - selected[-1]), -a, w)
                for w, (a, b, _, _) in enumerate(windows)
                if a <= selected[0] and selected[-1] < b
            ]
            if covers:
                chosen = max(covers)[2]
                a, b, states, prefix = windows[chosen]
                indices = np.asarray(selected) - a
                # Sum each contiguous run by prefix subtraction; no repeated token-state reductions.
                breaks = np.flatnonzero(np.diff(indices) > 1) + 1
                runs = np.split(indices, breaks)
                mean = sum(
                    (prefix[run[-1] + 1] - prefix[run[0]] for run in runs)
                ) / len(indices)
                values = states[indices]
                cross = False
            else:
                values = []
                for i in selected:
                    candidates = [
                        (min(i - a, b - 1 - i), -a, w)
                        for w, (a, b, _, _) in enumerate(windows)
                        if a <= i < b
                    ]
                    chosen = max(candidates)[2]
                    a, _, states, _ = windows[chosen]
                    values.append(states[i - a])
                values = np.asarray(values)
                mean, cross = values.mean(0), True
                runs = [selected]
            # A parser head is a spaCy index; exact head character offsets are carried separately.
            head = row.get("head_offset", row["components"][0][0])
            hi = min(
                range(len(selected)), key=lambda j: abs(offsets[selected[j]][0] - head)
            )
            distances = np.abs(np.arange(len(selected)) - (len(selected) - 1) / 2)
            weights = np.exp(-distances / max(1, len(selected) / 4))
            weights /= weights.sum()
            for pool, vector in (
                ("mean-prefix", mean),
                ("head-token", values[hi]),
                ("fixed-center-attention", weights @ values),
            ):
                outputs[pool].append(self.normalize(vector))
            details.append(
                dict(
                    id=row["id"],
                    tokens=len(selected),
                    prefix_runs=len(runs),
                    cross_window=cross,
                    head_control="parser head"
                    if "head_offset" in row
                    else "first component token",
                )
            )
        outputs = {
            k: np.asarray(v, dtype=np.float32).reshape(len(rows), 1024)
            for k, v in outputs.items()
        }
        return outputs, dict(
            forward_calls=self.forward_calls - before[0],
            encoded_sequences=self.encoded_sequences - before[1],
            tokens=self.tokens - before[2],
            seconds=time.perf_counter() - started,
            window_count=len(windows),
            window_bounds=[[a, b] for a, b, _, _ in windows],
            source_tokens=len(ids),
            truncated_tokens=0,
            pooling_token_work=sum(d["tokens"] for d in details),
            prefix_token_work=sum(b - a for a, b, _, _ in windows),
            spans=details,
            model_contracts={k: asdict(c) for k, c in self.contracts.items()},
            cache_reused=False,
        )

    def isolated(self, rows, budget=None, batch_size=1):
        self.load()
        before = self.forward_calls, self.encoded_sequences, self.tokens
        started = time.perf_counter()
        sequences, records = [], []
        for row in rows:
            tokens = self.tokenizer(
                row["surface"], add_special_tokens=False, truncation=False
            )["input_ids"]
            if len(tokens) > self.max_tokens - 2:
                raise ValueError(
                    "Isolated control exceeds declared window; no implicit truncation"
                )
            sequences.append(
                [self.tokenizer.bos_token_id, *tokens, self.tokenizer.eos_token_id]
            )
        for start in range(0, len(sequences), batch_size):
            for states in self.forward(sequences[start : start + batch_size], budget):
                records.append(self.normalize(states[1:-1].astype(np.float64).mean(0)))
        return np.asarray(records), dict(
            forward_calls=self.forward_calls - before[0],
            encoded_sequences=self.encoded_sequences - before[1],
            tokens=self.tokens - before[2],
            seconds=time.perf_counter() - started,
            batch_size=batch_size,
            carrier="isolated-span",
            cache_reused=False,
        )

    def attach(self, message, rows, budget):
        vectors, receipt = self.encode(message.content, rows, budget)
        additions = []
        for pool, values in vectors.items():
            contract = self.contracts[pool]
            for row, vector in zip(rows, values):
                checksum = hashlib.sha256(vector.astype("<f4").tobytes()).hexdigest()
                view = identity(
                    "view", row["id"], contract.identity, message.content, checksum
                )
                target = self.output / (checksum + ".npy")
                if not target.exists():
                    temporary = target.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, vector, allow_pickle=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                additions.append(
                    [
                        "View",
                        view,
                        row["id"],
                        contract.identity,
                        str(target.resolve()),
                        checksum,
                    ]
                )
        receipt["independent_evidence"] = False
        return additions, receipt
