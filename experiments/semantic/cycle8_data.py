"""Cycle 8 data identities and reuse of frozen numerical evaluation primitives."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import digest

from .cycle5_extract import Cache
from .cycle7_evaluate import Evaluation as PreviousEvaluation
from .cycle7_extract import MODES
from .cycle7_metrics import labeled
from .cycle8_corpus import load


class Data:
    def __init__(self, root=".semantic/cycle-8", final=False):
        self.root = Path(root)
        self.rows, self.inventory = load(root, final)
        self.items = self.rows + self.inventory
        self.input_hash = digest(
            [[r["id"], r["text"], r["start"], r["end"]] for r in self.items]
        )
        self.lookup = {p["id"]: i for i, p in enumerate(self.inventory)}
        self.aliases = defaultdict(list)
        for i, p in enumerate(self.inventory):
            for alias in p["aliases"]:
                self.aliases[alias].append(i)
        self.pairs = [
            (i, self.lookup[c])
            for i, r in enumerate(self.rows)
            for c in r["candidates"]
        ]
        self.pair_rows = defaultdict(list)
        for i, (r, p) in enumerate(self.pairs):
            self.pair_rows[r].append((i, p))


class Evaluation(PreviousEvaluation):
    def __init__(self, root=".semantic/cycle-8", final=False):
        self.root = Path(root)
        self.data = Data(root, final)
        self.rows = labeled(self.data.rows, self.data.inventory)
        self.caches = {m: Cache(self.data, m, MODES[m]) for m in range(3)}
        self.vectors = {m: np.asarray(c.array, float) for m, c in self.caches.items()}
        self.complete = {
            m: np.array([i in c.completed for i in range(len(self.data.items))])
            for m, c in self.caches.items()
        }
        self.n = len(self.rows)


def read(name, root=".semantic/cycle-8"):
    return json.loads((Path(root) / (name + ".json")).read_text())


def gate(comparison, margin=0, strict=True):
    return bool(comparison.get("groups")) and all(
        g["adequate"]
        and g["adjusted"] is not None
        and (g["adjusted"][0] > margin if strict else g["adjusted"][0] >= margin)
        for g in comparison["groups"].values()
    )
