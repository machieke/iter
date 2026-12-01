"""Fresh-checkout exact corpus/cache/selected-fit verification without re-encoding."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_corpus import build
from .cycle5_evaluate import final_data
from .cycle5_extract import Cache


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(root, output):
    root = Path(root)
    data, _, _, selection, _ = final_data(root)
    report = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkout=str(Path.cwd()),
        source_tree_clean=not bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        reused_installed_environment=True,
        reused_pinned_weights_and_vector_caches=True,
        independent_reencoding=False,
        fits={},
        caches={},
    )
    with tempfile.TemporaryDirectory(
        prefix="reproduction-corpus-", dir=root
    ) as temporary:
        fresh = Path(temporary)
        (fresh / "sources").mkdir()
        (fresh / "sources/masc_wordsense.zip").symlink_to(
            (root / "sources/masc_wordsense.zip").resolve()
        )
        build(fresh, ".semantic/cycle-4")
        report["corpus"] = {}
        for name in (
            "rows.jsonl",
            "inventory.json",
            "manifest.json.gz",
            "sealed-final-labels.json",
            "source-conflicts.json",
        ):
            expected, actual = sha(root / name), sha(fresh / name)
            report["corpus"][name] = dict(
                expected=expected, actual=actual, exact=expected == actual
            )
            assert actual == expected, name
    caches = {}
    for model in range(3):
        for mode in set((selection["models"][str(model)]["selected"], "native")):
            cache = Cache(data, model, mode)
            caches[model, mode] = cache
            report["caches"][f"{model}-{mode}"] = dict(
                space_id=cache.identity["space_id"],
                input_hash=cache.identity["input_hash"],
                verified_completed_rows=len(cache.completed),
                shards=len(list(cache.path.glob("shard-*.json"))),
                all_completed_shard_hashes_verified=True,
            )
    registry = json.loads((root / "fit-registry.json").read_text())
    verified = []
    training_hashes = {}
    for name, fit in registry.items():
        identity = fit["identity"]
        source = caches[identity["source"], identity["source_mode"]]
        target = caches[identity["target"], identity["target_mode"]]
        assert identity["source_space"] == source.identity["space_id"]
        assert identity["target_space"] == target.identity["space_id"]
        key = (identity["n"], identity["seed"])
        if key not in training_hashes:
            training_hashes[key] = digest(
                [data.rows[i]["id"] for i in data.order(key[1])[: key[0]]]
            )
        assert identity["training_ids_hash"] == training_hashes[key]
        assert sha(fit["path"]) == fit["sha256"]
        arrays = np.load(fit["path"])
        assert arrays["linear"].shape == (source.array.shape[1], target.array.shape[1])
        assert arrays["offset"].shape == (target.array.shape[1],)
        assert (
            np.isfinite(arrays["linear"]).all() and np.isfinite(arrays["offset"]).all()
        )
        assert fit["source_only_target_query_encodings"] == 0
        verified.append(name)
    report["all_fit_audit"] = dict(
        verified=len(verified),
        cells=verified,
        checks=[
            "checksum",
            "finite arrays",
            "native dimensions",
            "exact nested training hash",
            "source/target space contract",
            "zero target query encodings",
        ],
    )
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            names = [
                name
                for name, fit in registry.items()
                if name.startswith("primary-")
                and fit["identity"]["source"] == source
                and fit["identity"]["target"] == target
                and fit["identity"]["seed"] == 0
            ]
            if not names:
                report["fits"][f"{source}-{target}"] = dict(status="BLOCKED_RESOURCE")
                continue
            name = max(names, key=lambda n: registry[n]["identity"]["n"])
            fit = registry[name]
            identity = fit["identity"]
            assert sha(fit["path"]) == fit["sha256"]
            ids = data.order(0)[: identity["n"]].tolist()
            x = caches[source, identity["source_mode"]].get(ids)
            y = caches[target, identity["target_mode"]].get(ids)
            a, b, _ = fit_moments(PairedMoments.from_arrays(x, y))
            old = np.load(fit["path"])
            error = max(
                float(np.max(abs(a - old["linear"]))),
                float(np.max(abs(b - old["offset"]))),
            )
            assert error <= 1e-8, (name, error)
            report["fits"][name] = dict(
                status="PASS",
                n=identity["n"],
                maximum_absolute_error=error,
                tolerance=1e-8,
            )
    report["status"] = "PASS"
    save(output, report)
    print(
        json.dumps({k: v for k, v in report.items() if k not in {"corpus", "caches"}}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.root, a.output)
