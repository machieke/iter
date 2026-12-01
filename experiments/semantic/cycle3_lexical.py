"""Supplementary training-frequency lexical prior, reported only with alias gating.

This stronger frequency control was added after the primary width sweep. It does
not alter selections or primary endpoints; it uses alignment-training labels,
never final labels, to fit the prior. Unknown remains an explicit candidate.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, digest

from .cycle3 import save
from .cycle3_corpus import nested_order
from .cycle3_extract import load_rows
from .cycle3_metrics import (
    fit_temperature,
    probabilities,
    probability_summary,
    rank_summary,
)


def run(root):
    root = Path(root)
    rows, inventory = load_rows(root)
    train = [r for r in rows if r["split"] == "train"]
    chosen = nested_order(train, 0)[:50000]
    counts = defaultdict(Counter)
    for i in chosen:
        counts[train[i]["expression"]][train[i]["concept"]] += 1
    query = [r for r in rows if r["split"] in {"calibration", "evaluation"}]
    scores = np.array(
        [[np.log1p(counts[r["expression"]][c["id"]]) for c in inventory] for r in query]
    )
    calibration = [i for i, r in enumerate(query) if r["split"] == "calibration"]
    final = [i for i, r in enumerate(query) if r["split"] == "evaluation"]
    cal_rows = [query[i] for i in calibration]
    final_rows = [query[i] for i in final]
    identity = digest(["training-frequency-gated", [train[i]["id"] for i in chosen]])
    fitted = fit_temperature(scores[calibration], cal_rows, inventory, True, identity)
    p = probabilities(scores[final], final_rows, inventory, fitted, identity)
    result = {
        "status": "supplementary control added after primary width results; never used for selection",
        "query_encoders": 0,
        "policy": "gated only; gold lemma aliases supplied just as in gated neural controls",
        "training_mentions": len(chosen),
        "training_hash": identity,
        "final_known": sum(r["target"] != UNKNOWN for r in final_rows),
        "retrieval": rank_summary(scores[final], final_rows, inventory, True),
        "calibration": fitted,
        "probability": probability_summary(p, final_rows, inventory),
    }
    save(root / "lexical-frequency.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    run(parser.parse_args().root)
