"""Ledger scaling at fixed history sizes, with a full-copy reference oracle."""

import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN
from perception.evidence import EvidenceLedger, EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory

from .cycle4_corpus import save


def packet(index, kind="snapshot", dependencies=(), retracts=()):
    return EvidencePacket(
        "span:" + str(index % 32),
        ["obs:" + str(index)],
        "source",
        str(index),
        {"a": 2.0 + (index % 3) / 10, "b": 0.5, UNKNOWN: 1.0},
        "structural-only",
        "shared-source",
        kind=kind,
        dependencies=list(dependencies),
        retracts=list(retracts),
    )


def posterior(memory):
    return {
        (s, h.candidate_concept_id): (h.probability, h.evidence_confidence, h.status)
        for s, hs in memory.hypotheses.items()
        for h in hs
    }


def stats(times):
    return dict(
        n=len(times),
        p50_seconds=float(np.quantile(times, 0.5)),
        p95_seconds=float(np.quantile(times, 0.95)),
        throughput_per_second=len(times) / sum(times),
    )


def run(root):
    root = Path(root)
    memory = WorkingMemory()
    ledger = IndexedEvidenceLedger(memory, ["structural-only"])
    report = dict(
        structural_only=True,
        sizes={},
        randomized_oracle_test="tests/test_semantic_indexed.py: 500 operations plus restarts",
        snapshot_persistence="Full serialization remains O(total history); worker SQLite snapshot behavior unchanged",
        complexity="Indexed affected-span history, reverse packet edges and reachable relations; active grouping cost depends on overlap/fanout",
    )
    max_drift = 0.0
    first = None
    stream = []
    for i in range(16384):
        p = packet(i)
        before = time.perf_counter()
        ledger.apply(p, ["a", "b"])
        stream.append(time.perf_counter() - before)
        if first is None:
            first = p
        n = i + 1
        if n not in {64, 256, 1024, 4096, 16384}:
            continue
        start = time.perf_counter()
        encoded = json.dumps(
            dict(memory=memory.snapshot(), ledger=ledger.snapshot()), sort_keys=True
        )
        serialization = time.perf_counter() - start
        state = json.loads(encoded)
        outputs = {}
        posteriors = []
        for kind, klass in [
            ("reference", EvidenceLedger),
            ("indexed", IndexedEvidenceLedger),
        ]:
            start = time.perf_counter()
            restored = WorkingMemory.restore(copy.deepcopy(state["memory"]))
            candidate = klass.restore(restored, copy.deepcopy(state["ledger"]))
            restore_time = time.perf_counter() - start
            times = []
            for j in range(16):
                new = packet(n + j)
                start = time.perf_counter()
                candidate.apply(new, ["a", "b"])
                times.append(time.perf_counter() - start)
            before = posterior(restored)
            start = time.perf_counter()
            candidate.apply(first, ["a", "b"])
            replay_time = time.perf_counter() - start
            assert posterior(restored) == before
            outputs[kind] = dict(
                **stats(times),
                restore_seconds=restore_time,
                replay_seconds=replay_time,
                work=getattr(candidate, "last_work", {}),
            )
            posteriors.append(posterior(restored))
        assert posteriors[0].keys() == posteriors[1].keys()
        drift = max(
            abs(posteriors[0][key][0] - posteriors[1][key][0]) for key in posteriors[0]
        )
        assert all(
            posteriors[0][key][1:] == posteriors[1][key][1:] for key in posteriors[0]
        )
        max_drift = max(max_drift, drift)
        report["sizes"][str(n)] = dict(
            methods=outputs,
            incremental_last32=stats(stream[-32:]),
            serialization_seconds=serialization,
            snapshot_bytes=len(encoded.encode()),
            posterior_drift=drift,
            history_events=len(memory.history),
            packets=n,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        report["maximum_drift"] = max_drift
        save(root / "ledger-performance.json", report)
        print("LEDGER", n, json.dumps(outputs), flush=True)
    # Separate active-clue profile: accumulated observations, same correlated source.
    clue = IndexedEvidenceLedger(WorkingMemory(), ["structural-only"])
    times = []
    for i in range(1024):
        start = time.perf_counter()
        clue.apply(packet(i, kind="clue"), ["a", "b"])
        times.append(time.perf_counter() - start)
    report["active_clue_1024"] = dict(
        last32=stats(times[-32:]),
        work=clue.last_work,
        larger_active_clue_sizes="DEFERRED: main 16k profile uses replacing snapshots; not a claim about arbitrary active-history fanout",
    )
    report["maximum_drift"] = max_drift
    save(root / "ledger-performance.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
