"""Rebuild corpus manifests and selected fits using a fresh checkout's code.

Invoke from an isolated checkout with .semantic linked to the recorded local
assets. No model download, final-label inspection or writes to fitted maps.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from perception.transfer import PairedMoments, fit_moments

from .cycle4 import PAIRS
from .cycle4_corpus import build, save
from .cycle4_fit import Data


def run(root, old_root):
    root = Path(root).resolve()
    data = Data(root)
    report = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkout=str(Path.cwd()),
        source_tree_clean=not bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        reused_environment=True,
        reused_pinned_weights_and_vector_caches=True,
        all_forward_passes_repeated=False,
        final_labels_used_for_selection=False,
        corpus={},
        fits={},
        arrays={},
    )
    with tempfile.TemporaryDirectory(prefix="iter-cycle4-corpus-") as temporary:
        fresh = Path(temporary)
        (fresh / "sources").mkdir()
        for name in ("wic", "wsd.zip"):
            (fresh / "sources" / name).symlink_to(root / "sources" / name)
        build(fresh, Path(old_root).resolve())
        expected = json.loads((root / "corpus-summary.json").read_text())
        actual = json.loads((fresh / "corpus-summary.json").read_text())
        for key in (
            "inventory_hash",
            "rows_hash",
            "manifest_hash",
            "sealed_label_hash",
        ):
            report["corpus"][key] = dict(
                expected=expected[key],
                actual=actual[key],
                exact=expected[key] == actual[key],
            )
        for name in (
            "manifest.json.gz",
            "wic-rows.json",
            "wic-selection-labels.json",
            "sealed-wic-labels.json",
        ):
            first = hashlib.sha256((root / name).read_bytes()).hexdigest()
            second = hashlib.sha256((fresh / name).read_bytes()).hexdigest()
            report["corpus"][name] = dict(
                expected=first, actual=second, exact=first == second
            )
        if not all(item["exact"] for item in report["corpus"].values()):
            raise AssertionError("Fresh archive-backed corpus reproduction differs")
    for model, meta in data.meta.items():
        with Path(meta["array"]).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        report["arrays"][str(model)] = dict(
            sha256=actual, exact=actual == meta["array_sha256"]
        )
        if not report["arrays"][str(model)]["exact"]:
            raise AssertionError("Representation cache checksum changed")
    ids = data.order(0)[:50000]
    for a, b in PAIRS:
        name = f"absolute-{a}-{b}-50000-0"
        meta = data.registry[name]
        path = Path(meta["file"])
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != meta["sha256"]:
            raise AssertionError("Selected map checksum changed")
        stored = np.load(path)
        linear, offset, _ = fit_moments(
            PairedMoments.from_arrays(data.value(a, ids), data.value(b, ids)),
            diagnostics=False,
        )
        errors = dict(
            linear_max_absolute=float(np.max(abs(linear - stored["linear"]))),
            offset_max_absolute=float(np.max(abs(offset - stored["offset"]))),
        )
        report["fits"][name] = errors | dict(
            tolerance=1e-8,
            passed=max(errors.values()) <= 1e-8,
            observations=len(ids),
            map_sha256=actual,
        )
        if not report["fits"][name]["passed"]:
            raise AssertionError("Fresh selected fit exceeds float64 tolerance")
    report["passed"] = True
    save(root / "fresh-reproduction.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    parser.add_argument("--old-root", default=".semantic/cycle-3")
    args = parser.parse_args()
    run(args.root, args.old_root)
