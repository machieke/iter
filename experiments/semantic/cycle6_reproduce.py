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
from .cycle6_corpus import build, sha
from .cycle6_extract import MODES, Data, PairCache
from .cycle6_resources import check_lease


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
    registry = json.loads((root / "alignment-registry.json").read_text())
    for name, record in registry.items():
        assert sha(record["path"]) == record["sha256"], name
        mapping = np.load(record["path"])
        assert mapping["linear"].shape == (1024, 1024) and mapping["offset"].shape == (
            1024,
        )
        assert all(np.isfinite(mapping[k]).all() for k in ("linear", "offset"))
    old = OldData(".semantic/cycle-5")
    old_caches = {m: Cache(old, m, MODES[m]) for m in range(3)}
    selection = json.loads((root / "alignment-selection.json").read_text())
    report["selected_refits"] = {}
    for direction, chosen in selection["directions"].items():
        record = registry[chosen["selected"]]
        identity = record["identity"]
        ids = old.order(0)[: identity["n"]].tolist()
        assert identity["training_ids_hash"] == digest([old.rows[i]["id"] for i in ids])
        x, y = old_caches[identity["source"]].get(ids), old_caches[
            identity["target"]
        ].get(ids)
        a, b, _ = fit_moments(
            PairedMoments.from_arrays(x, y),
            centered=True,
            ridge=1.0 if identity["kind"] == "ridge" else None,
        )
        expected = np.load(record["path"])
        error = max(
            float(np.max(abs(a - expected["linear"]))),
            float(np.max(abs(b - expected["offset"]))),
        )
        assert error <= 1e-8, (direction, error)
        report["selected_refits"][direction] = dict(
            selected=chosen["selected"],
            error=error,
            tolerance=1e-8,
            reused_training_vectors=True,
            fresh_neural_encoding=False,
        )
    report.update(
        status="PASS",
        all_map_hashes_verified=len(registry),
        scope="Fresh numerical refits using verified cached training representations",
    )
    save(output, report)
    print(json.dumps(report), flush=True)


def corpus(root, output):
    root = Path(root)
    report = header()
    with tempfile.TemporaryDirectory(prefix="cycle6-repack-", dir=root) as temporary:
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
    p.add_argument("--root", default=".semantic/cycle-6")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    dict(inference=inference, fits=fits, corpus=corpus)[a.stage](a.root, a.output)
