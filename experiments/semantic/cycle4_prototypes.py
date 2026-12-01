"""Inventory-only contextual specificity audit; no query labels or reselection."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle4_fit import Data


def run(root):
    root = Path(root)
    data = Data(root)
    grouped = defaultdict(list)
    for i, prototype in enumerate(data.inventory):
        grouped[prototype["text"][: prototype["end"]]].append(i)
    groups = [ids for ids in grouped.values() if len(ids) > 1]
    report = dict(
        scope="Exploratory inventory-only diagnostic; no final query labels, new model selection or threshold changes",
        prototype_format="Head at position zero, colon, definition; selected causal first-token states cannot see the subsequent definition",
        repeated_identical_head_groups=len(groups),
        prototypes_in_groups=sum(map(len, groups)),
        models={},
        intended_document_output={},
    )

    def measure(vectors):
        x = vectors.astype(np.float64)
        absolute, relative, cosine = [], [], []
        for ids in groups:
            v = x[ids]
            delta = v - v[0]
            absolute.append(float(np.max(abs(delta))))
            relative.append(
                float(
                    np.max(np.linalg.norm(delta, axis=1))
                    / max(np.linalg.norm(v[0]), 1e-300)
                )
            )
            unit = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
            cosine.append(float(np.max(np.maximum(0, 1 - unit @ unit[0]))))
        quantiles = [0, 0.5, 0.95, 1]
        return dict(
            max_absolute_difference_quantiles=np.quantile(absolute, quantiles).tolist(),
            max_relative_l2_difference_quantiles=np.quantile(
                relative, quantiles
            ).tolist(),
            max_cosine_distance_quantiles=np.quantile(cosine, quantiles).tolist(),
            groups_with_all_vectors_within_absolute_1e_4=int(
                np.sum(np.array(absolute) <= 1e-4)
            ),
            quantile_levels=quantiles,
            definition_specificity_is_not_semantic_grounding=True,
        )

    for model, meta in data.meta.items():
        report["models"][str(model)] = measure(data.prototypes(model)) | dict(
            selected_view=meta["views"][0], causal=meta["contracts"][0]["causal"]
        )
        path = root / "extras" / f"intended-output-{model}.npz"
        if path.exists():
            report["intended_document_output"][str(model)] = measure(
                np.load(path)["prototypes"]
            )
    save(root / "prototype-context-audit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    args = parser.parse_args()
    run(args.root)
