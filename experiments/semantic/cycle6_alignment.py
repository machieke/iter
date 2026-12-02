"""Fresh evaluation of exact-width maps; cached weights/vectors are explicit reuse."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as OldData
from .cycle5_metrics import labeled
from .cycle6_corpus import sha
from .cycle6_extract import MODES, Data
from .cycle6_metrics import paired


def fit(root, n_values=(5000, 10000), directions=None):
    root = Path(root)
    old = OldData(".semantic/cycle-5")
    old_registry = json.loads((old.root / "fit-registry.json").read_text())
    registry_path = root / "alignment-registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    cache = {m: Cache(old, m, MODES[m]) for m in range(3)}
    out = root / "maps"
    out.mkdir(exist_ok=True)
    for n in n_values:
        ids = old.order(0)[:n].tolist()
        if len(ids) != n:
            raise ValueError("Exact training population unavailable")
        for source, target in itertools.permutations(range(3), 2):
            if directions is not None and (source, target) not in directions:
                continue
            x, y = cache[source].get(ids), cache[target].get(ids)
            for kind in ("orthogonal", "ridge", "shuffled", "random"):
                name = f"{source}-{target}-{n}-{kind}"
                if name in registry:
                    if sha(registry[name]["path"]) != registry[name]["sha256"]:
                        raise ValueError("Registered map changed")
                    continue
                identity = dict(
                    source=source,
                    target=target,
                    n=n,
                    kind=kind,
                    seed=0,
                    source_space=cache[source].identity["space_id"],
                    target_space=cache[target].identity["space_id"],
                    training_ids_hash=digest([old.rows[i]["id"] for i in ids]),
                    precision="float64",
                    fresh_evaluation_source="FEWS",
                    training_source="Frozen Cycle 5 training representations",
                )
                key = (
                    f"primary-{source}-{target}-{n}-0"
                    if kind == "orthogonal"
                    else f"control-{source}-{target}-{kind}" if n == 50000 else None
                )
                reused = old_registry.get(key)
                started = time.perf_counter()
                if reused:
                    if sha(reused["path"]) != reused["sha256"]:
                        raise ValueError("Reused map checksum mismatch")
                    for field in (
                        "source_space",
                        "target_space",
                        "training_ids_hash",
                        "n",
                    ):
                        if reused["identity"][field] != identity[field]:
                            raise ValueError("Reused map contract mismatch: " + field)
                    source_path = Path(reused["path"])
                    path, info = source_path, reused["diagnostics"]
                else:
                    rng = np.random.default_rng(0)
                    target_vectors = (
                        y[rng.permutation(len(y))] if kind == "shuffled" else y
                    )
                    moments = PairedMoments.from_arrays(x, target_vectors)
                    a, b, info = fit_moments(
                        moments, centered=True, ridge=1.0 if kind == "ridge" else None
                    )
                    if kind == "random":
                        a, _ = np.linalg.qr(rng.normal(size=a.shape))
                        b = moments.mean_y - moments.mean_x @ a
                        info = dict(
                            kind="seeded random orthogonal with fitted translation",
                            rank=int(np.linalg.matrix_rank(a)),
                            condition=float(np.linalg.cond(a)),
                            orthogonality_error=float(
                                np.linalg.norm(a.T @ a - np.eye(a.shape[1]))
                            ),
                        )
                    path = out / (name + ".npz")
                    np.savez(path, linear=a, offset=b)
                registry[name] = dict(
                    identity=identity,
                    path=str(path),
                    sha256=sha(path),
                    diagnostics=info,
                    reused_map=bool(reused),
                    new_fit_seconds=0.0 if reused else time.perf_counter() - started,
                    source_only_target_query_encodings=0,
                    status="COMPLETED",
                )
                save(registry_path, registry)
                print(
                    json.dumps(
                        dict(
                            cell=name,
                            reused=bool(reused),
                            seconds=time.perf_counter() - started,
                        )
                    ),
                    flush=True,
                )


def ranks_global(
    query, prototypes, rows, inventory, query_valid, prototype_valid, top_k=0
):
    order = np.argsort([p["id"] for p in inventory])
    inverse = {inventory[p]["id"]: k for k, p in enumerate(order)}
    prototype = unit(prototypes[order])
    rank = np.full(len(rows), np.nan)
    best = np.full(len(rows), -1)
    recall = np.zeros((len(rows), 4), bool)
    top = np.full((len(rows), top_k), -1, dtype=int)
    for start in range(0, len(rows), 64):
        score = unit(query[start : start + 64]) @ prototype.T
        score[:, ~prototype_valid[order]] = -np.inf
        for j, row in enumerate(rows[start : start + 64]):
            i = start + j
            if not query_valid[i]:
                if row["targets"]:
                    rank[i] = np.inf
                continue
            best[i] = int(order[np.argmax(score[j])])
            if top_k:
                top[i] = order[np.argsort(-score[j], kind="stable")[:top_k]]
            if not row["targets"]:
                continue
            gold = [
                inverse[g] for g in row["targets"] if prototype_valid[order[inverse[g]]]
            ]
            rank[i] = min(
                (
                    1
                    + int(
                        np.sum(
                            (score[j] > score[j, g])
                            | ((score[j] == score[j, g]) & (np.arange(len(order)) < g))
                        )
                    )
                    for g in gold
                ),
                default=np.inf,
            )
            recall[i] = rank[i] <= np.array([2, 5, 10, 20])
    return dict(
        rank=rank,
        mrr=1 / rank,
        correct=np.where(np.isnan(rank), np.nan, rank == 1),
        best=best,
        recall=recall,
        top=top,
    )


def hubness(best):
    values, counts = np.unique(
        np.asarray(best)[np.asarray(best) >= 0], return_counts=True
    )
    return dict(
        successful_queries=int(counts.sum()),
        distinct_top1_concepts=len(values),
        largest_top1_share=float(counts.max() / counts.sum()) if len(counts) else None,
        top10_concepts_share=(
            float(np.sort(counts)[-10:].sum() / counts.sum()) if len(counts) else None
        ),
        scope="Top-1 occupancy, including unknown contexts; diagnostic, not intrinsic dimension or ground truth",
    )


def evaluate(root, stage):
    root = Path(root)
    final = stage == "final"
    data = Data(root, final)
    rows = labeled(data.rows, data.inventory)
    ids = [
        i
        for i, r in enumerate(rows)
        if r["split"] == ("final" if final else "development")
    ]
    sub = [rows[i] for i in ids]
    caches = {m: Cache(data, m, MODES[m]) for m in range(3)}
    vectors = {m: np.asarray(c.array, np.float64) for m, c in caches.items()}
    n = len(data.rows)
    registry = json.loads((root / "alignment-registry.json").read_text())
    natives = {}
    for m in range(3):
        valid = np.array([i in caches[m].completed for i in range(len(data.items))])
        natives[m] = ranks_global(
            vectors[m][ids], vectors[m][n:], sub, data.inventory, valid[ids], valid[n:]
        )
    report, chosen = {}, {}
    cache_path = root / "alignment-development-cache.json"
    development_cache = (
        json.loads(cache_path.read_text()) if cache_path.exists() else {}
    )
    lock = (
        json.loads((root / "alignment-selection.json").read_text()) if final else None
    )
    keys = (
        [v["selected"] for v in lock["directions"].values()]
        if final
        else list(registry)
    )
    for name in keys:
        record = registry[name]
        cache_key = digest([data.input_hash, record["sha256"], [r["id"] for r in sub]])
        if not final and name in development_cache:
            if development_cache[name]["key"] != cache_key:
                raise ValueError("Development alignment cache identity mismatch")
            report[name] = development_cache[name]["result"]
            continue
        source, target = record["identity"]["source"], record["identity"]["target"]
        for m, field in [(source, "source_space"), (target, "target_space")]:
            if caches[m].identity["space_id"] != record["identity"][field]:
                raise ValueError("Map does not match exact representation view")
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Map changed after fitting")
        mapping = np.load(record["path"])
        a, b = mapping["linear"], mapping["offset"]
        query = vectors[source][ids] @ a + b
        query_valid = np.array([i in caches[source].completed for i in ids])
        prototype_valid = np.array(
            [i in caches[target].completed for i in range(n, len(data.items))]
        )
        started = time.perf_counter()
        rank = ranks_global(
            query,
            vectors[target][n:],
            sub,
            data.inventory,
            query_valid,
            prototype_valid,
            top_k=20 if final else 0,
        )
        value = dict(
            mrr=float(np.nanmean(rank["mrr"])),
            accuracy=float(np.nanmean(rank["correct"])),
            recall={
                str(k): float(rank["recall"][np.isfinite(rank["mrr"]), j].mean())
                for j, k in enumerate([2, 5, 10, 20])
            },
            seconds=time.perf_counter() - started,
            target_query_encodings=0,
            inventory="Global scoped FEWS dictionary; no lexical alias gate",
            hubness=hubness(rank["best"]),
        )
        if final:
            comparison = paired(rank["mrr"], natives[target]["mrr"], sub, family=6)
            adequate = bool(comparison.get("groups")) and all(
                g["adequate"] and g["adjusted"]
                for g in comparison.get("groups", {}).values()
            )
            passed = adequate and all(
                g["adjusted"][0] >= -0.05 for g in comparison["groups"].values()
            )
            value.update(
                comparison=comparison,
                gate="PASS" if passed else "FAIL" if adequate else "INCONCLUSIVE",
            )
            # Full affine FP32 path versus FP64; rank/decision parity is measured.
            q32 = vectors[source][ids].astype(np.float32) @ a.astype(
                np.float32
            ) + b.astype(np.float32)
            rank32 = ranks_global(
                q32.astype(float),
                vectors[target][n:],
                sub,
                data.inventory,
                query_valid,
                prototype_valid,
                top_k=20,
            )
            value["precision"] = dict(
                max_vector_error=float(np.max(abs(query - q32))),
                best_agreement=float(np.mean(rank32["best"] == rank["best"])),
                top20_order_agreement=float(
                    np.mean(np.all(rank32["top"] == rank["top"], axis=1))
                ),
                rank_agreement=float(
                    np.mean(
                        (rank32["rank"] == rank["rank"])
                        | (np.isnan(rank32["rank"]) & np.isnan(rank["rank"]))
                    )
                ),
                scope="Uncalibrated retrieval decisions; posterior precision tested separately",
            )
            value["precision"]["ranking_eligibility"] = (
                "PASS"
                if all(
                    value["precision"][k] == 1.0
                    for k in (
                        "best_agreement",
                        "top20_order_agreement",
                        "rank_agreement",
                    )
                )
                else "FAIL"
            )
        report[name] = value
        if not final:
            development_cache[name] = dict(key=cache_key, result=value)
            save(cache_path, development_cache)
        print(json.dumps(dict(cell=name, stage=stage, **value)), flush=True)
    if not final:
        for source, target in itertools.permutations(range(3), 2):
            eligible = [k for k in report if k.startswith(f"{source}-{target}-")]
            primary = [
                k
                for k in eligible
                if registry[k]["identity"]["kind"] in {"orthogonal", "ridge"}
            ]
            selected = max(
                primary,
                key=lambda k: (report[k]["mrr"], -registry[k]["identity"]["n"], k),
            )
            five = max(
                report[k]["mrr"]
                for k in primary
                if registry[k]["identity"]["n"] == 5000
            )
            ten = max(
                report[k]["mrr"]
                for k in primary
                if registry[k]["identity"]["n"] == 10000
            )
            chosen[f"{source}-{target}"] = dict(
                selected=selected,
                pilot_10k_minus_5k=ten - five,
                opens_50k=ten - five >= 0.01,
                selected_map_sha256=registry[selected]["sha256"],
            )
        result = dict(
            input_hash=data.input_hash,
            directions=chosen,
            development=report,
            native={
                str(m): dict(
                    mrr=float(np.nanmean(r["mrr"])),
                    accuracy=float(np.nanmean(r["correct"])),
                )
                for m, r in natives.items()
            },
        )
        save(root / "alignment-selection.json", result)
        save("docs/semantic-perception/cycle-6-alignment-selection.json", result)
    else:
        result = dict(
            directions=report,
            native={
                str(m): dict(
                    mrr=float(np.nanmean(r["mrr"])),
                    accuracy=float(np.nanmean(r["correct"])),
                    hubness=hubness(r["best"]),
                )
                for m, r in natives.items()
            },
            identity_controls={},
        )
        for m in range(3):
            source = vectors[m][ids]
            mapped = source @ np.eye(source.shape[1]) + np.zeros(source.shape[1])
            error = float(np.max(abs(mapped - source)))
            if error != 0:
                raise ValueError("Same-space identity affine control changed vectors")
            result["identity_controls"][str(m)] = dict(
                space_id=caches[m].identity["space_id"],
                maximum_vector_error=error,
                retrieval=result["native"][str(m)],
                scope="Compatible same-space identity only; exact vectors imply identical deterministic retrieval, no cross-model identity claim",
            )
        save(root / "alignment-results.json", result)
        save("docs/semantic-perception/cycle-6-alignment-metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-6")
    a = p.parse_args()
    fit(a.root) if a.stage == "fit" else evaluate(a.root, a.stage)
