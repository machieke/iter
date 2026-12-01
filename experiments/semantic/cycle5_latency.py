"""Bounded real encoder/cache latency and matched neutral document carriers."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.scheduling import Budget, ProcessRunner

from .cycle4_corpus import save
from .cycle5_extract import deadline
from .cycle5_visibility import PAIRS, fixtures, make_encoder


class Echo:
    def echo(self, value):
        return value


async def ipc():
    runner, component = ProcessRunner(), Echo()
    values = np.ones((16, 1024), dtype=np.float64)
    times = []
    try:
        for _ in range(11):
            start = time.perf_counter()
            result = await runner.call(component, "echo", (values,), Budget(20, 1))
            assert np.array_equal(result, values)
            times.append(time.perf_counter() - start)
    finally:
        runner.close()
    return dict(
        cold_spawn_seconds=times[0],
        warm_p50=float(np.median(times[1:])),
        warm_p95=float(np.quantile(times[1:], 0.95)),
        payload_bytes=values.nbytes,
        scope="Echo transfer through actual persistent ProcessRunner; no model compute",
    )


def run(root, old_root, model):
    root = Path(root)
    end = deadline(root, model)
    mode = json.loads((root / f"selection-{model}.json").read_text())["selected"]
    rows, _ = fixtures()
    sample = rows[:4]
    enc = make_encoder(old_root, model, mode, batch_size=4)
    enc.backend.inference_deadline = end
    times = []
    for _ in range(6):
        if time.time() >= end:
            raise TimeoutError("Primary tier deadline before latency inference")
        start = time.perf_counter()
        values = enc.encode_records(sample)[0]
        times.append(time.perf_counter() - start)
    before = enc.forward_passes
    enc.cache_entries = 32
    enc.encode_records(sample)
    after_prime = enc.forward_passes
    cached = []
    for _ in range(20):
        start = time.perf_counter()
        result = enc.encode_records(sample)[0]
        assert np.array_equal(result, values)
        cached.append(time.perf_counter() - start)
    cache_forwards = enc.forward_passes - after_prime
    assert cache_forwards == 0
    neutral = [
        dict(
            id="neutral-definition:" + word,
            text=f"{word}: an unspecified meaning in this report.",
            start=0,
            end=len(word),
            expression=word,
        )
        for word, *_ in PAIRS
    ]
    if time.time() >= end:
        raise TimeoutError("Primary tier deadline before neutral carriers")
    documents = enc.encode_records(neutral, role="document")[0]
    np.savez(root / f"neutral-documents-{model}.npz", vectors=documents)
    save(
        root / f"latency-{model}.json",
        dict(
            model=model,
            mode=mode,
            space_id=enc.space.space_id,
            sample_hash=digest(sample),
            rows=4,
            cold_object_seconds=times[0],
            cold_scope="First model use in a fresh process; operating-system file cache not cleared",
            warm_samples=5,
            warm_p50=float(np.median(times[1:])),
            warm_p95=float(np.quantile(times[1:], 0.95)),
            warm_vectors_per_second=4 / float(np.mean(times[1:])),
            uncached_backend_forwards=before,
            cache_prime_backend_forwards=after_prime - before,
            cache_hits_backend_forwards=cache_forwards,
            cache_hit_p50=float(np.median(cached)),
            cache_hit_p95=float(np.quantile(cached, 0.95)),
            cache_returns_equal_vectors=True,
            batching_scope="Target-conditioned occurrences remain separate inputs; native spans can share one context forward",
            threads=1,
            batch_size=4,
            ipc=asyncio.run(ipc()),
            neutral_definition_hash=digest(neutral),
            neutral_definition_contract="Same exact occurrence offsets, carrier and document role as definitions; semantic suffix replaced, token length is not fixed",
            competing_workloads="Primary extraction and bounded high-width screen run concurrently; not isolated peak-throughput measurements",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    a = p.parse_args()
    run(a.root, a.old_root, a.model)
