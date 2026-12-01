"""Measured encoder-plus-retrieval latency at matched query encoder counts."""

import argparse
import os
import resource
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import LocalEmbeddingEncoder, RepresentationContract

from .cycle4 import scores
from .cycle4_corpus import save
from .cycle4_fit import Data


def run(root):
    data = Data(root)
    deadline = os.environ.get("ITER_CYCLE4_EXTRACTION_DEADLINE")
    if deadline and time.time() >= datetime.fromisoformat(deadline).timestamp():
        save(
            data.root / "latency-results.json",
            dict(
                status="BLOCKED_RESOURCE", reason="Primary extraction deadline reached"
            ),
        )
        return
    ids = sorted(
        (
            i
            for i in data.queries
            if data.rows[i]["split"] == "development"
            and len(data.rows[i]["text"].split()) <= 32
        ),
        key=lambda i: digest(data.rows[i]["id"]),
    )[:12]
    encoders, prototypes, cold = {}, {}, {}
    for model in range(3):
        encoders[model] = LocalEmbeddingEncoder(
            str(data.root / "models" / str(model)),
            RepresentationContract(**data.meta[model]["contracts"][0]),
            threads=1,
            batch_size=1,
        )
        start = time.monotonic()
        encoders[model]._load()
        cold[str(model)] = time.monotonic() - start
        prototypes[model] = data.prototypes(model)
    fit = np.load(data.root / "maps" / "absolute-0-2-50000-0.npz")
    cases = {
        "native-source": (0,),
        "native-target": (2,),
        "source-transfer": (0,),
        "two-encoder-native-fusion": (0, 2),
        "three-encoder-native-fusion": (0, 1, 2),
    }
    report = dict(
        status="EXECUTED",
        observations=len(ids),
        observation_hash=digest([data.rows[i]["id"] for i in ids]),
        split="development",
        inventory_concepts=len(data.inventory),
        cold_load_seconds=cold,
        threads_per_encoder=1,
        batch_size=1,
        conditions="Shared CPU; rotate method order per query; no isolated-device speedup claim",
        calibration_or_worker_ipc_included=False,
        methods={},
    )
    times = {key: [] for key in cases}
    passes = {key: [] for key in cases}
    parity = {str(m): 0.0 for m in range(3)}
    for index, row_id in enumerate(ids):
        keys = list(cases)
        keys = keys[index % len(keys) :] + keys[: index % len(keys)]
        for name in keys:
            if deadline and time.time() >= datetime.fromisoformat(deadline).timestamp():
                raise TimeoutError(
                    "Primary extraction deadline during measured latency cases"
                )
            before = {m: encoders[m].forward_passes for m in encoders}
            start = time.monotonic()
            vectors = {
                m: encoders[m].encode_records([data.rows[row_id]])[0]
                for m in cases[name]
            }
            if name == "source-transfer":
                result = scores(
                    vectors[0] @ fit["linear"] + fit["offset"], prototypes[2]
                )
            else:
                result = np.mean(
                    [scores(vectors[m], prototypes[m]) for m in cases[name]], axis=0
                )
            times[name].append(time.monotonic() - start)
            actual = {str(m): encoders[m].forward_passes - before[m] for m in encoders}
            passes[name].append(actual)
            if name == "source-transfer" and (
                actual["0"] != 1 or actual["1"] or actual["2"]
            ):
                raise AssertionError("Source-transfer path used a target query encoder")
            if (
                result.shape != (1, len(data.inventory))
                or not np.isfinite(result).all()
            ):
                raise AssertionError("Invalid end-to-end retrieval output")
            for m, vector in vectors.items():
                parity[str(m)] = max(
                    parity[str(m)],
                    float(np.max(abs(vector - data.value(m, np.array([row_id]))))),
                )
    for name in cases:
        report["methods"][name] = dict(
            p50=float(np.quantile(times[name], 0.5)),
            p95=float(np.quantile(times[name], 0.95)),
            mean=float(np.mean(times[name])),
            trials=len(times[name]),
            times=times[name],
            measured_encoder_forward_batches=passes[name],
        )
    report["batch_extraction_parity"] = dict(
        max_absolute_error=parity, tolerance=1e-4, passed=max(parity.values()) <= 1e-4
    )
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(Path(root) / "latency-results.json", report)
    if not report["batch_extraction_parity"]["passed"]:
        raise AssertionError(
            "Fresh per-query encoding differs from cached batch representations"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    args = p.parse_args()
    run(args.root)
