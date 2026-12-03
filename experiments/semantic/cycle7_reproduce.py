"""Clean-checkout verification: cached refits, fresh forwards and corpus reconstruction."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from perception.candidate import Candidate, CandidateRequest, LocalCandidateScorer
from perception.contracts import digest
from perception.transfer import PairedMoments, fit_moments

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_extract import Data as OldData
from .cycle5_visibility import make_encoder
from .cycle6_corpus import sha
from .cycle7_corpus import build
from .cycle7_extract import MODES, Data, PairCache
from .cycle7_resources import check_lease


def header():
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError("Verification requires a clean checkout")
    return dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkout=str(Path.cwd()),
        source_tree_clean=True,
        reused_environment=True,
        reused_pinned_weights=True,
        independent_download=False,
    )


def inference(root, output):
    root = Path(root)
    report = header()
    deadline, lease = check_lease(root, verification=True)
    data = Data(root)
    selected = json.loads((root / "candidate-selection.json").read_text())
    report["candidate_inference"] = {}
    for model in (0, 1):
        template = selected["models"][str(model)]["template"]
        cache = PairCache(data, model, template)
        indices = sorted(
            (
                i
                for i in cache.completed
                if data.rows[data.pairs[i][0]]["split"] == "development"
                and cache.valid[i]
            ),
            key=lambda i: digest(
                [
                    data.rows[data.pairs[i][0]]["id"],
                    data.inventory[data.pairs[i][1]]["id"],
                ]
            ),
        )[:16]
        requests = []
        for i in indices:
            r, p = data.pairs[i]
            row, concept = data.rows[r], data.inventory[p]
            requests.append(
                CandidateRequest(
                    row["id"],
                    row["text"],
                    row["start"],
                    row["end"],
                    row["surface"],
                    Candidate(concept["id"], concept["definition"]),
                )
            )
        backend = LocalCandidateScorer(
            root / "models" / str(model),
            template=template,
            kind="nli" if model == 1 else "relevance",
            batch_size=4,
            threads=4,
            cache_size=0,
            inference_deadline=deadline,
            heartbeat=lease,
        )
        fresh = backend.score_batch(requests)
        if any(
            s.compatibility is None or s.input_hash != r.input_hash
            for s, r in zip(fresh, requests)
        ):
            raise ValueError("Fresh candidate inference failed exact input contract")
        error = float(
            np.max(
                abs(
                    np.array([s.compatibility for s in fresh])
                    - cache.values[indices, 0]
                )
            )
        )
        if error > 1e-4:
            raise ValueError(
                "Fresh candidate scores differ beyond declared FP32 batch tolerance"
            )
        report["candidate_inference"][str(model)] = dict(
            scorer_id=backend.scorer_id,
            inputs=len(indices),
            max_score_error=error,
            tolerance=1e-4,
            forward_calls=backend.forward_passes,
            input_hash=digest([r.input_hash for r in requests]),
            cache_results_reused=False,
        )
        del backend
    report["native_inference"] = {}
    for model in (0, 1, 2):
        cache = Cache(data, model, MODES[model])
        encoder = make_encoder(
            ".semantic/cycle-4",
            model,
            MODES[model],
            threads=3 if model == 0 else 4,
            batch_size=4,
        )
        encoder.backend.inference_deadline = deadline
        if model == 1:
            encoder.backend.early_exit = True
        profile = {}
        for role, candidates in [
            (
                "query",
                [i for i, r in enumerate(data.rows) if r["split"] == "development"],
            ),
            ("document", list(range(len(data.rows), len(data.items)))),
        ]:
            ids = sorted(
                (i for i in candidates if i in cache.completed),
                key=lambda i: digest(data.items[i]["id"]),
            )[:4]
            check_lease(root, verification=True)
            fresh = encoder.encode_records([data.items[i] for i in ids], role=role)[0]
            error = float(np.max(abs(fresh - cache.get(ids))))
            if error > 1e-4:
                raise ValueError(
                    f"Fresh native vectors differ: {model}/{role}: {error}"
                )
            profile[role] = dict(
                inputs=len(ids),
                maximum_absolute_error=error,
                tolerance=1e-4,
                input_hash=digest([data.items[i]["id"] for i in ids]),
            )
        report["native_inference"][str(model)] = dict(
            space_id=cache.identity["space_id"],
            roles=profile,
            forward_calls=encoder.forward_passes,
            token_count=encoder.tokens,
            vector_results_reused=False,
        )
        del encoder
    report["status"] = "PASS"
    report["source_tree_clean_after"] = not bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    assert report["source_tree_clean_after"]
    save(output, report)
    print(json.dumps(report), flush=True)


def fits(root, output):
    root = Path(root)
    report = header()
    data = Data(root)
    report["cache_audit"] = {}
    for model in range(3):
        cache = Cache(data, model, MODES[model])
        report["cache_audit"][str(model)] = dict(
            space_id=cache.identity["space_id"],
            verified_rows=len(cache.completed),
            expected_rows=len(data.items),
            shard_count=len(list(cache.path.glob("shard-*.json"))),
        )
    selected = json.loads((root / "candidate-selection.json").read_text())
    for model in (0, 1):
        cache = PairCache(data, model, selected["models"][str(model)]["template"])
        report["cache_audit"]["candidate-" + str(model)] = dict(
            scorer_id=cache.identity["scorer_id"],
            verified_pairs=len(cache.completed),
            expected_pairs=len(data.pairs),
            failed_over_budget=int((~cache.valid[list(cache.completed)]).sum()),
        )
    registries = (
        "map-registry.json",
        "learned-map-registry.json",
        "control-map-registry.json",
        "readout-registry.json",
        "joint-map-registry.json",
    )
    verified = 0
    for name in registries:
        for entry in json.loads((root / name).read_text()).values():
            if entry["status"] != "COMPLETED":
                continue
            assert sha(entry["path"]) == entry["sha256"]
            arrays = np.load(entry["path"])
            assert all(np.isfinite(arrays[k]).all() for k in arrays.files)
            verified += 1
    from perception.spectral import Spectrum, procrustes

    from .cycle7_alignment import matrices
    from .cycle7_learned import supervision, train

    old = OldData(".semantic/cycle-5")
    old_caches = {m: Cache(old, m, MODES[m]) for m in range(3)}
    selection = json.loads((root / "alignment-selection.json").read_text())
    development = json.loads((root / "map-development-metrics.json").read_text())
    supervised, label_hash, _ = supervision()
    report["selected_refits"] = {}
    for direction, chosen in selection["directions"].items():
        for family in ("baseline", "selected"):
            record = selection["maps"][development[chosen[family]["cells"][0]]["map"]]
            identity = record["identity"]
            ids = old.order(identity["seed"])[: identity["n"]].tolist()
            assert identity["training_ids_hash"] == digest(
                [old.rows[i]["id"] for i in ids]
            )
            source, target = identity["source"], identity["target"]
            x, y = (np.asarray(old_caches[m].get(ids), float) for m in (source, target))
            kind = identity["kind"]
            if kind.startswith("selected-"):
                sx, sy = Spectrum.fit(x), Spectrum.fit(y)
                ta, tb = sx.operator(
                    identity["alpha_source"], identity["epsilon"]
                ), sy.operator(identity["alpha_target"], identity["epsilon"])
                u, _, vt = np.linalg.svd(
                    ta @ ((x - sx.mean).T @ (y - sy.mean)) @ tb, full_matrices=False
                )
                a = np.linalg.solve(tb.T, (ta @ (u @ vt)).T).T
                b = sy.mean - sx.mean @ a
            elif kind in ("orthogonal", "scaled", "ridge"):
                a, b, _ = fit_moments(
                    PairedMoments.from_arrays(x, y),
                    centered=True,
                    ridge=1.0 if kind == "ridge" else None,
                )
                if kind == "scaled":
                    a *= np.linalg.norm(y - y.mean(0)) / np.linalg.norm(x - x.mean(0))
                    b = y.mean(0) - x.mean(0) @ a
            elif kind == "rectangular-pca512":
                basis = Spectrum.fit(x).basis[:, :512]
                a = basis @ procrustes((x - x.mean(0)) @ basis, y - y.mean(0))
                b = y.mean(0) - x.mean(0) @ a
            else:
                triples = (
                    (
                        supervised[source][0],
                        supervised[target][1],
                        supervised[target][2],
                    )
                    if identity.get("objective") == "supervised"
                    else None
                )
                if triples is not None:
                    assert identity["label_hash"] == label_hash
                base = (
                    "supervised-ridge"
                    if kind.startswith("supervised-ridge")
                    else "dense" if kind.startswith("dense") else kind
                )
                rate = float(kind.split("-lr")[1]) if "-lr" in kind else None
                penalty = float(kind.split("-lambda")[1]) if "-lambda" in kind else 1e-3
                a, b, _ = train(
                    x,
                    y,
                    triples,
                    base,
                    identity["seed"],
                    identity.get("reflections") or 32,
                    learning_rate=rate,
                    ridge_lambda=penalty,
                )
            expected_a, expected_b, _, _ = matrices(root, record)
            error = max(
                float(np.max(abs(a - expected_a))), float(np.max(abs(b - expected_b)))
            )
            assert error <= 1e-8, (direction, family, error)
            report["selected_refits"][direction + "/" + family] = dict(
                kind=kind,
                seed=identity["seed"],
                n=identity["n"],
                error=error,
                tolerance=1e-8,
                reused_training_vectors=True,
                fresh_neural_encoding=False,
            )
            print(direction, family, error, flush=True)
    report.update(
        status="PASS",
        all_map_readout_hashes_verified=verified,
        scope="Fresh numerical refits using verified cached training vectors; all map/readout file hashes independently rechecked",
    )
    save(output, report)
    print(json.dumps(report), flush=True)


def corpus(root, output):
    root = Path(root)
    report = header()
    with tempfile.TemporaryDirectory(prefix="cycle7-repack-", dir=root) as temporary:
        fresh = Path(temporary)
        (fresh / "sources").mkdir()
        for name in ("fews", "fews.zip"):
            (fresh / "sources" / name).symlink_to((root / "sources" / name).resolve())
        build(fresh)
        report["artifacts"] = {}
        for name in (
            "rows.jsonl",
            "inventory.json",
            "manifest.json.gz",
            "sealed-final-labels.json",
        ):
            if name == "sealed-final-labels.json":
                expected = json.loads((root / "corpus-summary.json").read_text())[
                    "sealed_labels_sha256"
                ]
                actual = json.loads((fresh / "corpus-summary.json").read_text())[
                    "sealed_labels_sha256"
                ]
            else:
                expected, actual = sha(root / name), sha(fresh / name)
            assert expected == actual, name
            report["artifacts"][name] = dict(
                expected=expected, reproduced=actual, exact=True
            )
    report.update(
        status="PASS",
        reused_source_archive=True,
        scope="Deterministic FEWS packaging reconstruction; auxiliary corpus hashes separately verified",
    )
    save(output, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inference", "fits", "corpus"])
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    dict(inference=inference, fits=fits, corpus=corpus)[a.stage](a.root, a.output)
