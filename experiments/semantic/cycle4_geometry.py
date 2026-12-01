"""Held-out paired geometry, displacement direction and path diagnostics.

Target queries are used only by this offline oracle diagnostic, not source-only
concept retrieval. No labels, routing decisions or representation selection here.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.representations import unit

from .cycle4_corpus import save
from .cycle4_evaluate import Scorer


def run(root):
    scorer = Scorer(root)
    data = scorer.data
    ids = np.array([i for i in data.queries if data.rows[i]["split"] == "evaluation"])
    rr = [data.rows[i] for i in ids]
    groups = defaultdict(list)
    for i, r in enumerate(rr):
        groups[r["expression"]].append(i)
    transitions = [
        (a, b) for group in groups.values() for a, b in zip(group[:-1], group[1:])
    ]
    first, second = np.array(transitions).T
    report = {}
    high_n = max(
        (m["n"] for m in scorer.methods.values() if m["kind"] == "highwidth"), default=0
    )
    for name, method in scorer.methods.items():
        kind = method["kind"]
        if not (
            kind == "primary"
            and method["n"] == 50000
            and method["seed"] == 0
            or kind == "highwidth"
            and method["n"] == high_n
            and method["seed"] == 0
            or kind == "canonical_joint"
            or kind == "path"
            or kind in {"displacement", "shuffled_delta"}
            or kind == "residual"
            and method["reference"] == "centroid"
            and method["subtraction"] == "none"
        ):
            continue
        a, b = method["source"], method["target"]
        source, target = data.value(a, ids), data.value(b, ids)
        residual = method.get("family", method.get("representation")) in {
            "residual",
            "displacement",
        }
        if residual:
            source = data.subtract(
                a,
                source,
                rr,
                method.get("reference", "centroid"),
                method.get("subtraction", "none"),
            )
            target = data.subtract(
                b,
                target,
                rr,
                method.get("reference", "centroid"),
                method.get("subtraction", "none"),
            )
        members = method["members"] if kind == "path" else [name]
        linear = np.eye(source.shape[1])
        offset = np.zeros(source.shape[1])
        for member in members:
            fit = np.load(scorer.methods[member]["file"])
            linear = linear @ fit["linear"]
            offset = offset @ fit["linear"] + (0 if residual else fit["offset"])
        query = source @ linear + offset
        directional = (source[second] - source[first]) @ linear
        reference = target[second] - target[first]
        valid = (np.linalg.norm(directional, axis=1) > 1e-8) & (
            np.linalg.norm(reference, axis=1) > 1e-8
        )
        paired = unit(query[:1000]) @ unit(target[:1000]).T
        diagonal = np.diag(paired)
        ranks = 1 + np.sum(paired > diagonal[:, None], axis=1)
        singular = np.linalg.svd(linear, compute_uv=False)
        threshold = max(linear.shape) * np.finfo(float).eps * singular.max()
        report[name] = dict(
            source=a,
            target=b,
            paired_cosine=float(np.mean(np.sum(unit(query) * unit(target), axis=1))),
            held_out_rmse=float(np.sqrt(np.mean((query - target) ** 2))),
            exact_pair_retrieval_n=len(paired),
            exact_pair_mrr=float(np.mean(1 / ranks)),
            exact_pair_recall_1=float(np.mean(ranks == 1)),
            tie_policy="optimistic ties; identical vectors are not unique identification",
            transition_cosine=float(
                np.mean(
                    np.sum(unit(directional[valid]) * unit(reference[valid]), axis=1)
                )
            )
            if valid.any()
            else None,
            transition_count=len(valid),
            nonzero_transition_count=int(valid.sum()),
            map_rank=int(np.sum(singular > threshold)),
            source_width=linear.shape[0],
            target_width=linear.shape[1],
            target_query_oracle_used=True,
            source_only_retrieval_changed=False,
            independent_pairwise_maps=kind != "canonical_joint",
            routing_enabled=False,
        )
        print("Geometry", name, flush=True)
    save(Path(root) / "geometry-results.json", report)
    energy = {}
    cached_energy = {}
    for name, method in scorer.methods.items():
        if method["kind"] not in {"pca", "random_projection"}:
            continue
        projection = np.load(data.root / "maps" / (name + "-projection.npz"))
        energy[name] = {}
        for role in ("source", "target"):
            model = method[role]
            key = (
                method["kind"],
                model,
                method["dimension"],
                method["seed"],
                method.get("n", 50000),
            )
            if key not in cached_energy:
                centered = data.value(model, ids) - projection[role + "_mean"]
                projected = centered @ projection[role]
                cached_energy[key] = float(
                    np.einsum("ij,ij->", projected, projected)
                    / max(np.einsum("ij,ij->", centered, centered), 1e-300)
                )
            energy[name][role + "_held_out_energy"] = cached_energy[key]
        energy[name]["fitted_on_final_data"] = False
    save(Path(root) / "projection-energy-results.json", energy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    run(args.root)
