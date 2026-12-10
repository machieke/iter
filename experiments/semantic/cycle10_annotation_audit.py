"""Post-final annotation-integrity audit; frozen primary results remain intact."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from .cycle4_corpus import save
from .cycle10_alignment import apply, normalize, rankings
from .cycle10_common import cohort, interval, ROOT
from .cycle10_relations import load, recognition


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = LatticeExtractor()
    records = []
    gallery = []
    gkeys = []
    queries = []
    native = []
    positives = []
    groups = []
    for i, row in enumerate(cohort("final")):
        record, x, doc = load(i, row, ROOT / "neural-final", extractor)
        by_occ = defaultdict(set)
        for m in record["mentions"]:
            by_occ[m["id"]].add(m["entity"])
        seen = set()
        unique = []
        for m in record["mentions"]:
            key = (m["id"], m["entity"])
            if key not in seen:
                seen.add(key)
                unique.append(m)
        ambiguous = sum(len(v) > 1 for v in by_occ.values())
        duplicate_entries = len(record["mentions"]) - len(unique)
        item = dict(
            id=row["id"],
            annotation_entries=len(record["mentions"]),
            unique_occurrence_entity_pairs=len(unique),
            duplicate_entries=duplicate_entries,
            ambiguous_occurrence_ids=ambiguous,
            cluster_partition_eligible=not ambiguous,
        )
        if ambiguous:
            records.append(item)
            continue
        record["mentions"] = unique
        item["unique_antecedent_retrieval"] = recognition(record, x, doc, row["labels"])
        records.append(item)
        with np.load(
            ROOT / "neural-final" / (str(i) + ".npz"), allow_pickle=False
        ) as arrays:
            y = {r["id"]: v for r, v in zip(record["rows"], arrays["mxbai"])}
        encountered = set()
        for m in sorted(unique, key=lambda m: m["components"]):
            key = (row["id"], m["entity"])
            if key not in encountered:
                encountered.add(key)
                gkeys.append(key)
                gallery.append(y[m["id"]])
            else:
                queries.append(x[m["id"]])
                native.append(y[m["id"]])
                positives.append(key)
                groups.append(row["id"])
    gallery = normalize(np.asarray(gallery, dtype=np.float64))
    x = np.asarray(queries, dtype=np.float64)
    y = np.asarray(native, dtype=np.float64)
    positive = [{gkeys.index(k)} for k in positives]
    native_rr, native_recall = rankings(normalize(y) @ gallery.T, positive)
    mapped = apply(ROOT / "alignment-5000/atom-procrustes.npz", x)
    mapped_rr, mapped_recall = rankings(normalize(mapped) @ gallery.T, positive)
    differences = [
        float(np.mean((mapped_rr - native_rr)[np.asarray(groups) == g]))
        for g in sorted(set(groups))
    ]
    graph = json.loads((ROOT / "graph-final/results.json").read_text())
    eligible = {r["id"] for r in records if r["cluster_partition_eligible"]}
    cluster_summary = {}
    for arm in graph["summary"]:
        rows = [r for r in graph["records"] if r["id"] in eligible and r["arm"] == arm]
        cluster_summary[arm] = {
            k: float(np.mean([r["metrics"]["clusters"][k]["f1"] for r in rows]))
            for k in ("muc", "b_cubed", "ceaf_e")
        }
    result = dict(
        status="POST_FINAL_AUDIT_ONLY",
        criteria="Deduplicate identical occurrence/entity annotation entries; exclude sources assigning an identical exact span to multiple gold entities from partition metrics and this transfer sensitivity audit",
        primary_results_replaced=False,
        models_or_thresholds_changed=False,
        records=records,
        duplicate_annotation_entries=sum(r["duplicate_entries"] for r in records),
        ambiguous_sources=sum(not r["cluster_partition_eligible"] for r in records),
        valid_partition_sources=len(eligible),
        cluster_macro_f1_on_valid_partitions=cluster_summary,
        unique_mention_transfer=dict(
            queries=len(x),
            gallery=len(gallery),
            groups=len(set(groups)),
            target_native_mrr=float(native_rr.mean()),
            source_only_5000_procrustes_mrr=float(mapped_rr.mean()),
            target_recall_at_8=float(native_recall.mean()),
            transferred_recall_at_8=float(mapped_recall.mean()),
            difference=interval(differences, family=24),
        ),
        neural_forwards=0,
        limitation="Supplementary integrity sensitivity analysis after final labels; primary acceptance uses frozen metrics and the failed transfer conclusion is retained",
    )
    save(output / "results.json", result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"records", "cluster_macro_f1_on_valid_partitions"}
            }
        )
    )


if __name__ == "__main__":
    run(ROOT / "annotation-audit")
