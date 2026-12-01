"""Exact absolute/residual/displacement registries with development-only path metadata."""

import argparse
import hashlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry
from perception.contracts import digest
from perception.representations import RepresentationContract, unit
from perception.transfer import TransformationGraph, affine_transformation

from .cycle4 import PAIRS
from .cycle4_corpus import save
from .cycle4_evaluate import Scorer
from .cycle4_metrics import interval, rank_rows, summary


def run(root):
    scorer = Scorer(root)
    data = scorer.data
    dev = np.array([i for i in data.queries if data.rows[i]["split"] == "development"])
    rows = [data.rows[i] for i in dev]
    development_hash = digest([r["id"] for r in rows])
    registry = TransformationRegistry(Path(root) / "transformation-registry")
    result = dict(routing_enabled=False, development_hash=development_hash, families={})
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["expression"]].append(i)
    transitions = []
    for group in groups.values():
        ordered = sorted(group, key=lambda i: rows[i]["id"])
        transitions.extend(zip(ordered[:-1], ordered[1:]))
    before, after = np.array(transitions).T
    native = {m: data.value(m, dev) for m in range(3)}
    delta = {m: native[m][after] - native[m][before] for m in range(3)}
    transition_rows = [rows[i] for i in after]

    def measure(name, a, b, linear, family):
        if family == "displacement":
            mapped = delta[a] @ linear
            valid = (np.linalg.norm(mapped, axis=1) > 1e-8) & (
                np.linalg.norm(delta[b], axis=1) > 1e-8
            )
            cosine = np.sum(unit(mapped) * unit(delta[b]), axis=1)
            values = np.where(valid, (cosine + 1) / 2, np.nan)
            score = float(np.nanmean(values))
            metrics = dict(
                normalized_direction_score=score,
                directional_cosine=2 * score - 1,
                valid_transitions=int(valid.sum()),
                functional_grounding_score=False,
            )
            uncertainty = interval(
                values, np.zeros(len(values)), transition_rows, "mean", "document"
            )
        else:
            value = scorer.prediction(name, dev)
            metrics = summary(value, rows, data.inventory, True)
            ranks = rank_rows(value, rows, data.inventory, True)
            uncertainty = interval(
                ranks["correct"],
                np.zeros(len(rows)),
                rows,
                "sense-balanced",
                "document",
            )
            score = metrics["sense_balanced_accuracy"]
        return metrics, uncertainty, score

    for family in ("absolute", "residual", "displacement"):
        graph = TransformationGraph()
        contracts = {}
        edges = {}
        names = {
            (a, b): f"absolute-{a}-{b}-50000-0"
            if family == "absolute"
            else f"residual-centroid-none-{a}-{b}"
            if family == "residual"
            else f"displacement-{a}-{b}"
            for a, b in PAIRS
        }
        for m in range(3):
            base = RepresentationContract(**data.meta[m]["contracts"][0])
            if family != "absolute":
                path = data.root / "references" / f"centroid-{m}.npz"
                with path.open("rb") as handle:
                    reference_hash = hashlib.file_digest(handle, "sha256").hexdigest()
                reference_id = (
                    "centroid:" + reference_hash
                    if family == "residual"
                    else "same-lexeme-independent-context-pair-v1"
                )
                base = replace(base, representation=family, reference_id=reference_id)
            contracts[m] = base
        for a, b in PAIRS:
            name = names[a, b]
            method = scorer.methods[name]
            fit = np.load(method["file"])
            metrics, uncertainty, score = measure(name, a, b, fit["linear"], family)
            transform = affine_transformation(
                fit["linear"],
                fit["offset"]
                if family == "absolute"
                else np.zeros(fit["linear"].shape[1]),
                contracts[a].space.space_id,
                contracts[b].space.space_id,
                method["transition_observation_hash"]
                if family == "displacement"
                else method["training_hash"],
                "cycle4-" + family,
                metrics,
            )
            identifier = registry.register(transform)
            domain = (
                "SemCor-development-context-transitions"
                if family == "displacement"
                else "SemCor-development-alias-gated"
            )
            graph.add(transform, domain, score, uncertainty, float(fit["linear"].size))
            edges[f"{a}-{b}"] = dict(
                transform_id=identifier,
                training_dataset_hash=transform.training_dataset_hash,
                source=contracts[a].space.space_id,
                target=contracts[b].space.space_id,
                development_metrics=metrics,
                uncertainty=uncertainty,
                cost_units="multiply-accumulates per vector",
                cost=fit["linear"].size,
            )
        paths = []
        for a, b in PAIRS:
            for path in graph.paths(
                contracts[a].space.space_id, contracts[b].space.space_id
            ):
                if len(path) == 2:
                    name = names[a, b]
                else:
                    c = next(
                        m for m in range(3) if contracts[m].space.space_id == path[1]
                    )
                    name = f"path-{family}-{a}-{c}-{b}"
                composed = graph.compose(path)
                metrics, uncertainty, score = measure(
                    name, a, b, composed.affine()[0], family
                )
                graph.validate_path(path, score, domain, development_hash, uncertainty)
                paths.append(
                    dict(
                        method=name,
                        spaces=list(path),
                        transform_id=composed.transformation_id,
                        development_metrics=metrics,
                        uncertainty=uncertainty,
                    )
                )
        result["families"][family] = dict(
            graph_id=graph.graph_id,
            edges=edges,
            paths=paths,
            runtime_selection_enabled=False,
        )
    save(Path(root) / "registry-results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    args = parser.parse_args()
    run(args.root)
