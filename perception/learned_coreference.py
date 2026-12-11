"""Pinned offline resolver evidence; exact native spans, no identity union."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

from .registration_lattice import source_version


class FastCorefEvidence:
    contract = (
        "fastcoref-2.1.6:e91dfff12879495d882ba9460d0c5d5dd44ade59:exact-offsets-v12"
    )

    def __init__(self, path, resource_root):
        self.path, self.resource_root = Path(path), Path(resource_root)
        self.model = None
        self.records = OrderedDict()
        self.forward_receipts = []

    def load(self):
        if self.model is not None:
            return
        from experiments.semantic.cycle8_resources import check_lease

        check_lease(self.resource_root)
        assets = json.loads((self.path / "asset-lock.json").read_text())
        for item in assets["files"]:
            with (self.path / item["name"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError("Pinned resolver checksum mismatch")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        import spacy
        from fastcoref import FCoref

        torch.set_num_threads(2)
        self.model = FCoref(
            model_name_or_path=str(self.path),
            device="cpu",
            nlp=spacy.blank("en"),
            enable_progress_bar=False,
        )

        def hook(module, args, kwargs):
            ids = args[0] if args else kwargs.get("input_ids")
            self.forward_receipts.append(
                dict(sequences=int(ids.shape[0]), padded_tokens=int(ids.numel()))
            )

        self.model.model.base_model.register_forward_pre_hook(hook, with_kwargs=True)

    def predict(self, message, rows, budget=None):
        from experiments.semantic.cycle8_resources import check_lease

        started = time.perf_counter()
        key = source_version(message)
        before = len(self.forward_receipts)
        if key not in self.records:
            check_lease(self.resource_root)
            if budget is not None:
                budget.check()
            self.load()
            prediction = self.model.predict([message.content], max_tokens_in_batch=512)[
                0
            ]
            owner = {}
            clusters = prediction.get_clusters(as_strings=False)
            for ci, cluster in enumerate(clusters):
                for a, b in cluster:
                    if (
                        not 0 <= a < b <= len(message.content)
                        or not message.content[a:b].strip()
                    ):
                        raise ValueError("Resolver source offset mismatch")
                    if (a, b) in owner and owner[a, b] != ci:
                        raise ValueError("Ambiguous resolver span identity")
                    owner[a, b] = ci
            self.records[key] = owner
            while len(self.records) > 4:
                self.records.popitem(last=False)
            check_lease(self.resource_root)
            if budget is not None:
                budget.check()
        owner = self.records[key]
        registered = {
            tuple(r["components"][0]): r["id"]
            for r in rows
            if len(r["components"]) == 1
        }
        matched = {span: registered[span] for span in owner if span in registered}
        links = {
            oid: [
                other
                for span2, other in matched.items()
                if span2[0] < span[0] and owner[span2] == owner[span]
            ]
            for span, oid in matched.items()
        }
        return links, dict(
            contract=self.contract,
            source_version=key,
            seconds=time.perf_counter() - started,
            matched=len(matched),
            emitted=len(owner),
            unmatched=len(owner) - len(matched),
            forwards=self.forward_receipts[before:],
            new_forwards=len(self.forward_receipts) - before,
            independent_support=False,
            permanent_merges=0,
            raw_clusters=[
                [[a, b] for (a, b), c in owner.items() if c == ci]
                for ci in sorted(set(owner.values()))
            ],
        )
