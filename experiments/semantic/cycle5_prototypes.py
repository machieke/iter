"""Matched-label experiential inventories and supervised controls, locked on development."""

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_extract import Cache, Data
from .cycle5_metrics import cosine, labeled, ranks

EXPERIENCE = ("single", "centroid", "multiple", "clustered", "hybrid")
CONTROLS = (
    "frequency",
    "definition-prior-0",
    "definition-prior-0.1",
    "definition-prior-0.3",
    "definition-prior-1",
    "ridge-classifier",
)


def build(data, cache, budget, n=5000):
    ids = data.order(0)[:n].tolist()
    lookup = {p["id"]: i for i, p in enumerate(data.inventory)}
    grouped = defaultdict(list)
    for i in ids:
        if data.rows[i]["concept"] in lookup:
            grouped[lookup[data.rows[i]["concept"]]].append(i)
    selected = {
        c: sorted(items, key=lambda i: digest(data.rows[i]["id"]))[:budget]
        for c, items in grouped.items()
    }
    ids = sorted(i for items in selected.values() for i in items)
    values = unit(cache.get(ids).astype(np.float64))
    positions = {i: j for j, i in enumerate(ids)}
    definitions = cache.get(range(len(data.rows), len(data.items))).astype(np.float64)
    single = definitions.copy()
    centroid = definitions.copy()
    counts = np.zeros(len(definitions))
    dispersion = []
    multi = []
    multi_concepts = []
    clustered = []
    cluster_concepts = []
    provenance = {}
    for c in range(len(definitions)):
        items = selected.get(c, [])
        if items:
            x = values[[positions[i] for i in items]]
            counts[c] = len(x)
            single[c] = x[0]
            centroid[c] = x.mean(0)
            dispersion.append(float(np.mean(1 - unit(x) @ unit(centroid[c]))))
            centers = [x[0]]
            for _ in range(min(3, len(x)) - 1):
                similarity = unit(x) @ unit(centers).T
                index = int(np.argmin(similarity.max(1)))
                centers.append(x[index])
            centers = np.array(centers)
            for _ in range(10):
                assignment = np.argmax(unit(x) @ unit(centers).T, axis=1)
                centers = np.array(
                    [
                        x[assignment == j].mean(0)
                        if np.any(assignment == j)
                        else centers[j]
                        for j in range(len(centers))
                    ]
                )
            provenance[data.inventory[c]["id"]] = dict(
                observation_ids=[data.rows[i]["id"] for i in items],
                source_documents=sorted({data.rows[i]["document"] for i in items}),
                supervision="gold training labels",
                version=1,
                source_reliability="not fitted; equal weights",
                dispersion=dispersion[-1],
            )
        else:
            x = definitions[c : c + 1]
            centers = x
        multi.extend(x)
        multi_concepts.extend([c] * len(x))
        clustered.extend(centers)
        cluster_concepts.extend([c] * len(centers))
    gram = values.T @ values + np.eye(values.shape[1])
    cross = np.zeros((values.shape[1], len(definitions)))
    for vector, i in zip(values, ids):
        cross[:, lookup[data.rows[i]["concept"]]] += vector
    classifier = np.linalg.solve(gram, cross)
    return dict(
        definitions=definitions,
        single=single,
        centroid=centroid,
        multiple=np.array(multi),
        multiple_concepts=np.array(multi_concepts),
        clustered=np.array(clustered),
        clustered_concepts=np.array(cluster_concepts),
        counts=counts,
        classifier=classifier,
        provenance=provenance,
        audit=dict(
            budget=budget,
            training_pool=n,
            actual_labels=len(ids),
            supported_concepts=int((counts > 0).sum()),
            insufficient_support=int((counts < budget).sum()),
            inventory_concepts=len(definitions),
            mean_dispersion=float(np.mean(dispersion)),
            mean_source_diversity=float(
                np.mean([len(p["source_documents"]) for p in provenance.values()])
            ),
            training_hash=digest([data.rows[i]["id"] for i in ids]),
            fallback="Definition retained for unsupported concepts",
            score_rule="Maximum cosine per concept; hybrid .5 definition + .5 centroid score",
            classifier="Global unit-vector ridge, lambda=1, same capped labels and no final observations",
            supervision="All controls receive identical selected observation labels; definitions alone use none",
        ),
    )


def score(method, q, pack):
    if method in {"definition", "single", "centroid"}:
        return cosine(q, pack["definitions" if method == "definition" else method])
    if method == "hybrid":
        return 0.5 * cosine(q, pack["definitions"]) + 0.5 * cosine(q, pack["centroid"])
    if method in {"multiple", "clustered"}:
        raw = cosine(q, pack[method])
        result = np.full((len(q), len(pack["definitions"])), -np.inf)
        # Reduce all exemplars of the same concept without changing candidate IDs.
        for i, c in enumerate(pack[method + "_concepts"]):
            result[:, c] = np.maximum(result[:, c], raw[:, i])
        return result
    if method == "frequency":
        return np.broadcast_to(
            np.log1p(pack["counts"]), (len(q), len(pack["counts"]))
        ).copy()
    if method.startswith("definition-prior-"):
        alpha = float(method.rsplit("-", 1)[-1])
        return cosine(q, pack["definitions"]) + alpha * np.log1p(pack["counts"])
    if method == "ridge-classifier":
        return unit(np.asarray(q, float)) @ pack["classifier"]
    raise ValueError("Unknown prototype score method")


def objective(values, rows, inventory):
    ranked = ranks(values, rows, inventory, True)
    weights, _ = balanced_weights(rows, ranked["known"])
    return float(np.nansum(ranked["correct"] * weights)) if weights.any() else None


def lock_model(root, old_root, model):
    data = Data(root)
    selection = json.loads((data.root / f"selection-{model}.json").read_text())
    cache = Cache(data, model, selection["selected"], old_root)
    ids = data.split("development")
    rows = labeled([data.rows[i] for i in ids], data.inventory)
    q = cache.get(ids)
    report = dict(
        model=model,
        space_id=cache.identity["space_id"],
        selection_hash=digest(selection),
        development_hash=digest([r["id"] for r in rows]),
        training_size=5000,
        budgets={},
        final_labels_opened=False,
    )
    candidates = []
    for budget in (1, 5, 10, 25):
        pack = build(data, cache, budget)
        values = {}
        for method in ("definition",) + EXPERIENCE + CONTROLS:
            start = time.perf_counter()
            scores = score(method, q, pack)
            values[method] = dict(
                macro=objective(scores, rows, data.inventory),
                scoring_seconds=time.perf_counter() - start,
            )
        control = max(CONTROLS, key=lambda method: (values[method]["macro"], method))
        for method in EXPERIENCE:
            candidates.append((-values[method]["macro"], budget, method, control))
        report["budgets"][str(budget)] = dict(
            audit=pack["audit"], methods=values, best_matched_control=control
        )
        save(data.root / f"prototype-development-{model}.json", report)
    _, budget, method, control = min(candidates)
    report["selected"] = dict(budget=budget, method=method, matched_control=control)
    pack = build(data, cache, budget)
    report["selected_training_hash"] = pack["audit"]["training_hash"]
    save(data.root / f"prototype-lock-{model}.json", report)
    save(data.root / f"prototype-provenance-{model}.json", pack["provenance"])
    print("PROTOTYPES", model, report["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    a = p.parse_args()
    lock_model(a.root, a.old_root, a.model)
