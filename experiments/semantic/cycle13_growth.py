"""Cumulative native registration growth; synthetic vector allocation is labeled."""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from perception.atomspace import ARITIES, AtomSpace, canonical, variable as V
from perception.contracts import Message
from perception.joint_grounding import JointPipeline as LazyPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_resources import sample_processes


def hashes(space):
    result = {}
    for head, n in ARITIES.items():
        atoms = space.query([head, *[V(str(i)) for i in range(n)]], limit=100000)
        result[head] = dict(
            count=len(atoms),
            sha256=hashlib.sha256(
                canonical(sorted(atoms, key=canonical)).encode()
            ).hexdigest(),
        )
    return result


def run(output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    space = AtomSpace(output / "store", runtime, timeout=60)
    ex = RegistrationLattice(budget=64)
    pipeline = LazyPipeline(space, ex)
    insert = []
    read = []
    records = []
    messages = []
    count = 0
    try:
        for requested in [64, 1024, 4096, 16384]:
            forecast = dict(
                occurrences=requested,
                estimated_native_bytes=requested * 8192,
                eager_vector_bytes=requested * 1024 * 4,
                admission="Complete registration cell, <=32768 pending operations; neural inference not included",
            )
            if (
                forecast["estimated_native_bytes"] + forecast["eager_vector_bytes"]
                > 1024**3
            ):
                records.append(
                    dict(
                        requested=requested,
                        status="BLOCKED_RESOURCE",
                        forecast=forecast,
                    )
                )
                continue
            while count < requested:
                index = len(messages)
                text = " ".join(f"Entity{index}_{j}" for j in range(72)) + " arrived."
                m = Message(
                    f"growth-{index}",
                    "authored",
                    "growth-author",
                    "2026-12-11T00:00:00Z",
                    text,
                    f"discourse-{index % 8}",
                )
                t = time.perf_counter()
                receipt = pipeline.register(m, Budget(60, 0))
                insert.append(time.perf_counter() - t)
                assert receipt["registered"] == 64
                count += 64
                messages.append(m)
                t = time.perf_counter()
                assert len(pipeline.rows(m.message_id)) == 64
                read.append(time.perf_counter() - t)
            native = space.stats()
            journal = (output / "store/journal.jsonl").stat().st_size
            t = time.perf_counter()
            pipeline.invalidate(messages[0].message_id, f"correction-{requested}")
            correction = time.perf_counter() - t
            # Allocation benchmark only: values are synthetic, never attached as semantic views.
            t = time.perf_counter()
            eager = np.lib.format.open_memmap(
                output / f"eager-{requested}.npy",
                mode="w+",
                dtype=np.float32,
                shape=(requested, 1024),
            )
            eager[:] = 0
            eager.flush()
            del eager
            eager_s = time.perf_counter() - t
            t = time.perf_counter()
            np.save(
                output / f"lazy-{requested}.npy",
                np.zeros((min(32, requested), 1024), dtype=np.float32),
            )
            lazy_s = time.perf_counter() - t
            records.append(
                dict(
                    requested=requested,
                    status="EXECUTED",
                    forecast=forecast,
                    native=native,
                    journal_bytes=journal,
                    insertion_seconds=dict(
                        zip(
                            ["p50", "p95", "p99"],
                            map(float, np.quantile(insert, [0.5, 0.95, 0.99])),
                        )
                    ),
                    readback_seconds=dict(
                        zip(
                            ["p50", "p95", "p99"],
                            map(float, np.quantile(read, [0.5, 0.95, 0.99])),
                        )
                    ),
                    percentile_unit="64-occurrence message batch, cumulative population",
                    registered_process_rss_bytes=sample_processes([os.getpid()])[0],
                    correction_seconds=correction,
                    eager_vector_bytes=(output / f"eager-{requested}.npy")
                    .stat()
                    .st_size,
                    lazy_vector_bytes=(output / f"lazy-{requested}.npy").stat().st_size,
                    eager_allocation_seconds=eager_s,
                    lazy_allocation_seconds=lazy_s,
                    allocation_scope="Synthetic 1024D float32 storage only, zero neural forwards and no semantic View attachment",
                    source_retention="All source/evidence/history retained; no archival policy enabled",
                )
            )
            save(output / "progress.json", records)
            print(json.dumps(records[-1]), flush=True)
        original = hashes(space)
    finally:
        space.close()
    t = time.perf_counter()
    with AtomSpace(output / "store", runtime, timeout=60) as restored:
        restart_seconds = time.perf_counter() - t
        restored_hashes = hashes(restored)
    shutil.copytree(
        output / "store",
        output / "rebuilt",
        ignore=shutil.ignore_patterns("owner.lock", "runtime.stderr.log"),
    )
    t = time.perf_counter()
    with AtomSpace(output / "rebuilt", runtime, timeout=60) as rebuilt:
        rebuild_seconds = time.perf_counter() - t
        rebuilt_hashes = hashes(rebuilt)
    assert original == restored_hashes == rebuilt_hashes
    save(
        output / "results.json",
        dict(
            records=records,
            restart_seconds=restart_seconds,
            rebuild_seconds=rebuild_seconds,
            native_hashes=original,
            retained_rebuilt_exact=True,
            scope="Cumulative authored growth; no constant-time or total-memory claim",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.runtime)
