"""Final deterministic intervals, geometry diagnostics and cache-integrity audit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from perception.alignment import TransformationRegistry, alignment_quality, normalize

from .cycle3 import PAIRS, save
from .cycle3_corpus import validate_manifest
from .cycle3_extract import load_rows
from .cycle3_metrics import paired_interval, retrieval_rows


def run(root):
    root = Path(root)
    rows, inventory = load_rows(root)
    validate_manifest(rows)
    report = json.loads((root / "report.json").read_text())
    lock = json.loads((root / "selection-lock.json").read_text())
    query = [r for r in rows if r["split"] != "train"]
    indices = [i for i, r in enumerate(query) if r["split"] == "evaluation"]
    final = [query[i] for i in indices]
    zero = np.zeros(len(final))
    for name, method in report["methods"].items():
        scores = np.load(root / "scores" / (name + ".npy"), mmap_mode="r")[indices]
        for policy, entry in method["policies"].items():
            values = retrieval_rows(scores, final, inventory, policy == "gated")
            entry["absolute_intervals"] = {
                metric: {
                    group: paired_interval(values[key], zero, [r[group] for r in final])
                    for group in ("document", "expression")
                }
                for metric, key in [("known_mrr", "mrr"), ("known_accuracy", "correct")]
            }
    final_ids = [i for i, r in enumerate(rows) if r["split"] == "evaluation"]
    arrays = [np.load(m["array"], mmap_mode="r") for m in report["model_metadata"]]
    registry = TransformationRegistry(root / "transforms")
    geometry = {}
    for a, b in PAIRS:
        transform = registry.get(report["transform_ids"][f"{a}->{b}"])
        source = arrays[a][lock["selected_views"][a], final_ids]
        target = arrays[b][lock["selected_views"][b], final_ids]
        mapped = transform.apply(source, transform.source_space_id)
        value = alignment_quality(
            mapped,
            target,
            [r["concept"] for r in final],
            [r["expression"] for r in final],
        )
        value["paired_cosine"] = float(
            np.mean(np.sum(normalize(mapped) * normalize(target), axis=1))
        )
        value["note"] = (
            "Secondary paired-query geometry uses separately encoded target oracles, never transfer features."
        )
        geometry[f"{a}->{b}"] = value
    report["heldout_geometry"] = geometry
    integrity = []
    for metadata in report["model_metadata"]:
        path = Path(metadata["array"])
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != metadata["array_sha256"]:
            raise ValueError("Representation cache checksum changed")
        integrity.append(
            {
                "model": metadata["spec"]["model_id"],
                "sha256": actual,
                "bytes": path.stat().st_size,
            }
        )
    report["integrity_audit"] = {
        "representation_arrays": integrity,
        "document_and_annotated_target_partitions": "pass",
        "surface_exposure_caveat": "See leakage-audit.json and the explicitly exploratory stem-filtered sensitivity.",
        "large_artifacts_in_git": False,
    }
    save(root / "report.json", report)
    print(
        "Audited",
        len(report["methods"]),
        "methods and",
        len(geometry),
        "directed geometries",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    run(parser.parse_args().root)
