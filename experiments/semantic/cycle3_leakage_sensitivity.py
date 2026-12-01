"""Post-audit sensitivity: remove incidental held-out expression stems from fitting.

Keep the original locked representations and final observations. This is an
exploratory robustness check, not a fresh preregistered holdout or recalibration.
"""

import argparse
import json
import re
from functools import lru_cache

import numpy as np
from nltk.stem import SnowballStemmer

from perception.alignment import TransformationRegistry, normalize
from perception.contracts import SemanticSpace, digest
from perception.transfer import PairedMoments, affine_transformation, fit_moments

from .cycle3 import PAIRS, load, save
from .cycle3_corpus import nested_order
from .cycle3_metrics import paired_interval, rank_summary, retrieval_rows


def run(root):
    root, rows, inventory, metadata, arrays, train = load(root)
    lock = json.loads((root / "selection-lock.json").read_text())
    stemmer = SnowballStemmer("english")

    @lru_cache(maxsize=None)
    def stem(word):
        return stemmer.stem(word)

    reserved = {
        r["expression"]
        for r in rows
        if r["split"] == "evaluation" and "heldout_expression" in r["tracks"]
    }
    patterns = {
        tuple(stem(w) for w in re.findall(r"\w+", phrase)) for phrase in reserved
    }
    contexts = {r["context_id"]: r["text"] for r in rows if r["split"] == "train"}
    banned = set()
    for identifier, text in contexts.items():
        tokens = [stem(w) for w in re.findall(r"\w+", text.casefold())]
        if any(
            tuple(tokens[i : i + len(p)]) == p
            for p in patterns
            for i in range(len(tokens) - len(p) + 1)
        ):
            banned.add(identifier)
    eligible = [i for i in train if rows[i]["context_id"] not in banned]
    selected = [
        eligible[i] for i in nested_order([rows[i] for i in eligible], 0)[:50000]
    ]
    if len(selected) < 50000:
        raise ValueError("Strict sensitivity has insufficient 50k training coverage")
    training_hash = digest([rows[i]["id"] for i in selected])
    final_ids = [i for i, r in enumerate(rows) if r["split"] == "evaluation"]
    final_rows = [rows[i] for i in final_ids]
    heldout = np.array(
        [i for i, r in enumerate(final_rows) if "heldout_expression" in r["tracks"]]
    )
    query_rows = [r for r in rows if r["split"] != "train"]
    score_ids = [i for i, r in enumerate(query_rows) if r["split"] == "evaluation"]
    x = [
        np.asarray(a[v, selected], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    q = [
        np.asarray(a[v, final_ids], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    p = [
        np.asarray(a[v, len(rows) :], dtype=float)
        for a, v in zip(arrays, lock["selected_views"])
    ]
    registry = TransformationRegistry(root / "strict-transforms")
    result = {
        "status": "exploratory sensitivity after surface audit; frozen layers, no confidence model reused",
        "reserved_expressions": sorted(reserved),
        "excluded_training_contexts": len(banned),
        "excluded_training_mentions": len(train) - len(eligible),
        "eligible_mentions": len(eligible),
        "training_mentions": len(selected),
        "training_documents": len({rows[i]["document"] for i in selected}),
        "training_hash": training_hash,
        "heldout_expression_queries": len(heldout),
        "methods": {},
        "limitations": [
            "Targets and documents were already disjoint in the primary experiment; this additionally removes incidental stem-matched context exposure.",
            "No claim of zero pretraining, synonym or semantic exposure. Original development selection is retained.",
            "Only four held-out expressions; no independent new labels. Calibration and routing are not reused for these new transforms.",
        ],
    }
    for a, b in PAIRS:
        m, o, info = fit_moments(PairedMoments.from_arrays(x[a], x[b]))
        scores = normalize(q[a] @ m + o) @ normalize(p[b]).T
        original = np.load(
            root / "scores" / f"transfer-d768-{a}-{b}.npy", mmap_mode="r"
        )[score_ids]
        changed = retrieval_rows(scores, final_rows, inventory)["mrr"]
        baseline = retrieval_rows(original, final_rows, inventory)["mrr"]
        source = SemanticSpace(
            **metadata[a]["spaces"][lock["selected_views"][a]]
        ).space_id
        target = SemanticSpace(
            **metadata[b]["spaces"][lock["selected_views"][b]]
        ).space_id
        t = affine_transformation(
            m, o, source, target, training_hash, "strict-stem-filtered-full-width"
        )
        result["methods"][f"{a}->{b}"] = {
            "transform_id": registry.register(t),
            "all_final": rank_summary(scores, final_rows, inventory),
            "heldout_expression": rank_summary(
                scores[heldout], [final_rows[i] for i in heldout], inventory
            ),
            "paired_all": paired_interval(
                changed, baseline, [r["document"] for r in final_rows]
            ),
            "paired_heldout_expression": paired_interval(
                changed[heldout],
                baseline[heldout],
                [final_rows[i]["expression"] for i in heldout],
            ),
            "cross_rank": info["cross_covariance"]["rank"],
        }
    save(root / "leakage-sensitivity.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    run(parser.parse_args().root)
