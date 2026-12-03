"""Clean-checkout cached refits and deterministic corpus reconstruction."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import cycle8_student
from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as PairedData
from .cycle6_corpus import sha
from .cycle7_alignment import matrices
from .cycle7_extract import MODES
from .cycle7_learned import supervision
from .cycle7_reproduce import fits as baseline_fits
from .cycle8_data import read
from .cycle8_metric import train as metric_train


def header():
    return dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        clean_checkout=not bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        dependencies_and_weights_reused=True,
        independent_replication_claimed=False,
    )


def fits(root, output):
    root = Path(root)
    report = header()
    lock = read("retrieval-selection", root)
    registry = read("method-registry", root)
    report["verified_artifacts"] = 0
    for path in (root / "metric-registry.json", root / "student-registry.json"):
        for entry in json.loads(path.read_text()).values():
            if entry["status"] != "COMPLETED":
                continue
            assert sha(entry["path"]) == entry["sha256"]
            with np.load(entry["path"]) as arrays:
                assert all(np.isfinite(arrays[k]).all() for k in arrays.files)
            report["verified_artifacts"] += 1
    report["metric_refits"] = {}
    triples, _, _ = supervision()
    paired = PairedData(".semantic/cycle-5")
    caches = {m: Cache(paired, m, MODES[m]) for m in range(3)}
    for selected in [*lock["directions"].values(), *lock["native_metrics"].values()]:
        name = selected["cells"][0]
        entry = registry[name]["entry"]
        identity = entry["identity"]
        a, b, seed, kind = (identity[k] for k in ("source", "target", "seed", "kind"))
        if entry["base_map"] is not None:
            linear, offset, _, _ = matrices(".semantic/cycle-7", entry["base_map"])
        else:
            linear, offset = np.eye(1024), np.zeros(1024)
        ids = paired.order(seed)[: entry["paired_rows"]]
        x, y = (np.asarray(caches[m].get(ids), float) for m in (a, b))
        started = time.perf_counter()
        result, diagnostic = metric_train(
            triples[a][0],
            triples[b][1],
            triples[b][2],
            x,
            y,
            linear,
            offset,
            kind,
            seed,
        )
        original = np.load(entry["path"])
        errors = {k: float(np.max(abs(v - original[k]))) for k, v in result.items()}
        if max(errors.values()) > 1e-8:
            raise ValueError("Selected metric cached refit changed")
        report["metric_refits"][name] = dict(
            errors=errors,
            tolerance=1e-8,
            seconds=time.perf_counter() - started,
            exact=all(v == 0 for v in errors.values()),
        )
    del triples, caches, paired, x, y
    report["student_refits"] = {}
    with tempfile.TemporaryDirectory(
        prefix="cycle8-student-refit-", dir=root
    ) as directory:
        q, p, tq, tp, scores, gold, metadata = cycle8_student.prepare(Path(directory))
        original_meta = read("teacher-training", root)
        assert all(
            metadata[k] == original_meta[k]
            for k in (
                "training_id_hash",
                "inventory_hash",
                "label_hash",
                "means",
                "scales",
                "score_hash",
            )
        )
        cycle8_student.TRAIN_SCALES = metadata["scales"]
        for model, selected in lock["students"].items():
            model = int(model)
            name = selected["cells"][0]
            entry = registry[name]["entry"]
            kind, seed = (entry["identity"][k] for k in ("kind", "seed"))
            started = time.perf_counter()
            if kind in {"orthogonal", "ridge"}:
                w, b = cycle8_student.analytic(q[model], tq, kind)
                arrays = dict(linear=w, offset=b, prototype_projection=np.empty((0, 0)))
            else:
                w, b = cycle8_student.analytic(q[model], tq, "ridge")
                arrays, _ = cycle8_student.optimize(
                    q[model], p[model], tp, scores, gold, w, b, kind, seed
                )
            original = np.load(entry["path"])
            errors = {
                k: float(np.max(abs(v - original[k]))) if v.size else 0.0
                for k, v in arrays.items()
            }
            if max(errors.values()) > 1e-8:
                raise ValueError("Selected student cached refit changed")
            report["student_refits"][name] = dict(
                errors=errors,
                tolerance=1e-8,
                seconds=time.perf_counter() - started,
                exact=all(v == 0 for v in errors.values()),
            )
        del q, p, tq, tp, scores
    baseline_output = root / "validation-frozen-baseline-refits.json"
    baseline_fits(".semantic/cycle-7", baseline_output)
    report["frozen_baseline_refits"] = json.loads(baseline_output.read_text())
    report["status"] = "PASS"
    save(output, report)


def corpus(root, output):
    from .cycle8_aux_corpus import multiwoz, prior_index, redocred
    from .cycle8_corpus import build

    root = Path(root)
    report = header()
    report["artifacts"] = {}
    with tempfile.TemporaryDirectory(prefix="cycle8-repack-", dir=root) as directory:
        fresh = Path(directory)
        (fresh / "sources").mkdir()
        for name in ("fews", "fews.zip"):
            (fresh / "sources" / name).symlink_to((root / "sources" / name).resolve())
        (fresh / "new-sources").symlink_to((root / "new-sources").resolve())
        build(fresh)
        index = prior_index(fresh)
        multiwoz(fresh, index)
        redocred(fresh, index)
        for name in (
            "rows.jsonl",
            "inventory.json",
            "manifest.json.gz",
            "multiwoz-corpus.json",
            "multiwoz-schemas.json",
            "multiwoz-manifest.json",
            "redocred-corpus.json",
            "redocred-manifest.json",
            "relation-vocabulary.json",
        ):
            expected, actual = sha(root / name), sha(fresh / name)
            if expected != actual:
                raise ValueError("Corpus reconstruction differs: " + name)
            report["artifacts"][name] = dict(
                expected=expected, reproduced=actual, exact=True
            )
        for name, key, file in (
            ("corpus-summary", "sealed_labels_sha256", "sealed-final-labels.json"),
            ("multiwoz-summary", "labels_sha256", "multiwoz-sealed-labels.json"),
            ("redocred-summary", "labels_sha256", "redocred-sealed-labels.json"),
        ):
            expected, actual = read(name, root)[key], read(name, fresh)[key]
            if expected != actual:
                raise ValueError("Sealed label reconstruction differs")
            report["artifacts"][file] = dict(
                expected=expected, reproduced=actual, exact=True
            )
    report.update(
        status="PASS",
        reused_source_archives=True,
        scope="All three primary/auxiliary corpus manifests reconstructed, no new label-based selection",
    )
    save(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fits", "corpus"])
    p.add_argument("--root", default=".semantic/cycle-8")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    {"fits": fits, "corpus": corpus}[a.stage](a.root, a.output)
