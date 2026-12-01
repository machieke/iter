"""Measured map precision, retrieval, serialization and extraction resource costs."""

import argparse
import json
import os
import pickle
import platform
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .cycle4 import PAIRS, scores
from .cycle4_corpus import save
from .cycle4_fit import Data


def timings(call, repetitions=20):
    call()
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return dict(
        p50=float(np.quantile(durations, 0.5)),
        p95=float(np.quantile(durations, 0.95)),
        repetitions=repetitions,
    )


def run(root):
    data = Data(root)
    root = Path(root)
    dev = np.array(
        [i for i in data.queries if data.rows[i]["split"] == "development"][:512]
    )
    report = dict(
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=version("numpy"),
            torch=version("torch"),
            transformers=version("transformers"),
        ),
        maps={},
        extraction={},
        api_spend_usd=0,
        live_api_calls=0,
        latency_conditions="Shared CPU during local research; not a controlled isolated-device speed comparison",
    )
    for a, b in PAIRS:
        name = f"absolute-{a}-{b}-50000-0"
        fit = np.load(data.registry[name]["file"])
        x = data.value(a, dev)
        a64, b64 = fit["linear"], fit["offset"]
        a32, b32 = a64.astype(np.float32), b64.astype(np.float32)
        reference = x @ a64 + b64
        fast = x @ a32 + b32
        p = data.prototypes(b)
        sr, sf = scores(reference, p), scores(fast, p)
        report["maps"][name] = dict(
            fp64_matrix_bytes=a64.nbytes,
            fp32_matrix_bytes=a32.nbytes,
            multiply_accumulates_per_vector=a64.size,
            fp32_max_absolute_error=float(np.max(abs(reference - fast))),
            fp32_score_max_absolute_error=float(np.max(abs(sr - sf))),
            development_argmax_disagreement=float(
                np.mean(sr.argmax(1) != sf.argmax(1))
            ),
            fp32_tolerance=1e-4,
            fp32_parity=bool(np.max(abs(reference - fast)) <= 1e-4),
            float64_apply=timings(lambda: x[:1] @ a64 + b64),
            float32_apply=timings(lambda: x[:1] @ a32 + b32),
            float32_batch_512=timings(lambda: x @ a32 + b32, 5),
            retrieval_6578=timings(lambda: scores(fast[:1], p), 10),
            study_inference="float64 affine map followed by float32 cosine scores",
        )
    vector = data.value(0, dev[:1])[0]
    payload = vector.tolist()
    report["serialization"] = dict(
        width=len(vector),
        json_bytes=len(json.dumps(payload).encode()),
        pickle_bytes=len(pickle.dumps(payload)),
        float32_bytes=vector.astype(np.float32).nbytes,
        json_dump=timings(lambda: json.dumps(payload)),
        pickle_dump=timings(lambda: pickle.dumps(payload)),
        note="Vector serialization microbenchmark; actual worker IPC/end-to-end timing is reported separately",
    )
    for path in sorted(root.glob("*-*.json")):
        if not path.name.startswith(("pilot-", "full-")):
            continue
        meta = json.loads(path.read_text())
        folder = Path(meta["array"]).parent
        shards = [json.loads(p.read_text()) for p in folder.glob("shard-*.json")]
        times = np.array([s["seconds"] for s in shards])
        report["extraction"][path.stem] = {
            key: value for key, value in meta.items() if key not in {"ids", "contracts"}
        }
        report["extraction"][path.stem].update(
            shards=len(shards),
            shard_latency_p50=float(np.quantile(times, 0.5)) if len(times) else None,
            shard_latency_p95=float(np.quantile(times, 0.95)) if len(times) else None,
            tokens_per_second=sum(s["tokens"] for s in shards) / max(sum(times), 1e-12),
        )
    physical = 0
    apparent = 0
    for directory, _, files in os.walk(root):
        for filename in files:
            stat = os.lstat(Path(directory) / filename)
            physical += stat.st_blocks * 512
            apparent += stat.st_size
    report["artifacts"] = dict(
        physical_bytes=physical,
        apparent_bytes=apparent,
        symlink_targets_not_double_counted=True,
        budget_bytes=80 * 1024**3,
        within_budget=physical <= 80 * 1024**3,
    )
    report["benchmark_peak_rss_kib"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss
    report["implementation_revision"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    report["dirty_at_measurement"] = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    save(root / "performance-results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    args = parser.parse_args()
    run(args.root)
