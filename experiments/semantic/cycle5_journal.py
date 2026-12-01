"""Bounded replay journal throughput including periodic full checkpoints."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.indexed_ledger import IndexedEvidenceLedger
from perception.journal import JournaledEvidenceLedger
from perception.memory import WorkingMemory

from .cycle4_corpus import save
from .cycle5_ledger import packet, posterior, stats


def run(root):
    root = Path(root)
    path = root / "ledger-journal.sqlite3"
    if path.exists():
        raise ValueError("Preserve existing journal; use a fresh benchmark root")
    journal = JournaledEvidenceLedger(path, ["structural-only"], 256)
    reference = IndexedEvidenceLedger(WorkingMemory(), ["structural-only"])
    times = []
    report = dict(
        checkpoint_interval=256,
        sizes={},
        scope="Packet-only API; worker full snapshots unchanged",
        complexity="Replay has at most 255 journal events after a successful checkpoint. Full checkpoint serialization, retained history, index rebuild and restore remain O(total history).",
    )
    for i in range(16384):
        p = packet(i)
        start = time.perf_counter()
        journal.apply(p, ["a", "b"])
        times.append(time.perf_counter() - start)
        reference.apply(p, ["a", "b"])
        if i + 1 not in {64, 256, 1024, 4096, 16384}:
            continue
        before = posterior(journal.memory)
        journal.close()
        start = time.perf_counter()
        journal = JournaledEvidenceLedger(path, ["structural-only"], 256)
        restart = time.perf_counter() - start
        expected = posterior(reference.memory)
        after = posterior(journal.memory)
        drift = max(abs(after[k][0] - expected[k][0]) for k in after)
        assert before == after and set(after) == set(expected)
        report["sizes"][str(i + 1)] = dict(
            last64_including_checkpoints=stats(times[-64:]),
            all_update_p50=float(np.quantile(times, 0.5)),
            all_update_p95=float(np.quantile(times, 0.95)),
            max_update_seconds=max(times),
            restart_seconds=restart,
            replayed_events=journal.replayed_events,
            posterior_drift=drift,
            checkpoint_sequence=journal.checkpoint_sequence,
            database_bytes=sum(
                p.stat().st_size for p in root.glob("ledger-journal.sqlite3*")
            ),
            checkpoint_state_bytes=journal.connection.execute(
                "SELECT length(payload) FROM checkpoint"
            ).fetchone()[0],
        )
        save(root / "journal-performance.json", report)
        print("JOURNAL", i + 1, json.dumps(report["sizes"][str(i + 1)]), flush=True)
    journal.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    a = p.parse_args()
    run(a.root)
