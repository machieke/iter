"""Bounded reusable full-context token states and independently scheduled pooling."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import asdict

import numpy as np

from .atomspace import identity
from .late_chunking import ContextEncoder


class LazyContextEncoder(ContextEncoder):
    def __init__(
        self, *args, token_cache_bytes=128 * 1024**2, max_source_tokens=8192, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.token_cache_bytes = int(token_cache_bytes)
        self.max_source_tokens = int(max_source_tokens)
        self.contexts = OrderedDict()
        self.evictions = 0

    def prepare(self, text, budget=None):
        started = time.perf_counter()
        key = identity("token-context", self.contracts["mean-prefix"].identity, text)
        if key in self.contexts:
            self.contexts.move_to_end(key)
            return key, dict(
                forward_calls=0,
                encoded_sequences=0,
                tokens=0,
                seconds=time.perf_counter() - started,
                cache_reused=True,
                cache_bytes=sum(v[3] for v in self.contexts.values()),
                evictions=self.evictions,
            )
        self.load()
        before = self.forward_calls, self.encoded_sequences, self.tokens
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        if not ids or len(ids) > self.max_source_tokens:
            raise ValueError(
                "TOKEN_CONTEXT_ADMISSION: original source remains registered"
            )
        size = self.max_tokens - 2
        forecast = 0
        for start in range(0, len(ids), size - self.overlap):
            end = min(len(ids), start + size)
            forecast += (end - start) * 2 * 1024 * 8 + 1024 * 8
            if end == len(ids):
                break
        if forecast > self.token_cache_bytes:
            raise ValueError(
                "TOKEN_CACHE_ADMISSION: complete context exceeds cache before forwarding"
            )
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
            states.flags.writeable = False
            prefix.flags.writeable = False
            windows.append((start, end, states, prefix))
            if end == len(ids):
                break
        used = sum(s.nbytes + p.nbytes for _, _, s, p in windows)
        if used > self.token_cache_bytes:
            raise ValueError("TOKEN_CACHE_ADMISSION: context larger than entire cache")
        while (
            self.contexts
            and sum(v[3] for v in self.contexts.values()) + used
            > self.token_cache_bytes
        ):
            self.contexts.popitem(last=False)
            self.evictions += 1
        self.contexts[key] = (text, offsets, tuple(windows), used)
        return key, dict(
            forward_calls=self.forward_calls - before[0],
            encoded_sequences=self.encoded_sequences - before[1],
            tokens=self.tokens - before[2],
            seconds=time.perf_counter() - started,
            cache_reused=False,
            cache_bytes=sum(v[3] for v in self.contexts.values()),
            evictions=self.evictions,
            window_count=len(windows),
            source_tokens=len(ids),
            truncated_tokens=0,
        )

    def encode(self, text, rows, budget=None):
        key, preparation = self.prepare(text, budget)
        outputs, receipt = self.pool(key, rows, budget)
        for k in ("forward_calls", "encoded_sequences", "tokens", "seconds"):
            receipt[k] += preparation[k]
        receipt["preparation"] = preparation
        return outputs, receipt

    def pool(self, key, rows, budget=None):
        started = time.perf_counter()
        if budget is not None:
            budget.check()
        if key not in self.contexts:
            raise KeyError("Evicted context; explicit prepare required before pooling")
        text, offsets, windows, _ = self.contexts[key]
        self.contexts.move_to_end(key)
        ids = offsets  # Length only; token IDs are not needed for pure pooling.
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
            forward_calls=0,
            encoded_sequences=0,
            tokens=0,
            seconds=time.perf_counter() - started,
            window_count=len(windows),
            window_bounds=[[a, b] for a, b, _, _ in windows],
            source_tokens=len(ids),
            truncated_tokens=0,
            pooling_token_work=sum(d["tokens"] for d in details),
            prefix_token_work=sum(b - a for a, b, _, _ in windows),
            spans=details,
            model_contracts={k: asdict(c) for k, c in self.contracts.items()},
            cache_reused=True,
        )
