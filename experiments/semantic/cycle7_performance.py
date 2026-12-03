"""History/fanout scaling against full-copy recomputation, with real persistence."""

import copy
import json
import sqlite3
import time
from pathlib import Path

from perception.contracts import UNKNOWN
from perception.evidence import EvidenceLedger, EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory

from .cycle4_corpus import save
from .cycle5_ledger import packet, posterior


def build(index, span, dependencies=(), kind="clue", source="root"):
    return EvidencePacket(
        span,
        ["cycle7:" + str(index)],
        source,
        str(index),
        {"a": 1.5, "b": 0.6, UNKNOWN: 1.0},
        "structural-only",
        "overlap:" + span,
        kind=kind,
        dependencies=list(dependencies),
    )


def run(root):
    root = Path(root)
    memory = WorkingMemory()
    ledger = IndexedEvidenceLedger(memory, ["structural-only"])
    report = (
        json.loads((root / "performance.json").read_text())
        if (root / "performance.json").exists()
        else dict(
            cells={},
            scope="Structural performance; synthetic packets, not semantic quality",
            complexity="Snapshot/restore/SQLite payload scales with history; dependency invalidation scales with reachable fanout",
            maximum_posterior_drift=0.0,
            maximum_replay_drift=0.0,
        )
    )
    connection = sqlite3.connect(root / "performance.sqlite3")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS checkpoints (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
    )
    for i in range(16384):
        ledger.apply(packet(i), ["a", "b"])
        n = i + 1
        if n not in {64, 1024, 16384}:
            continue
        if all(f"{n}/{fanout}" in report["cells"] for fanout in (1, 8, 64)):
            continue
        state = dict(memory=memory.snapshot(), ledger=ledger.snapshot())
        for fanout in (1, 8, 64):
            if f"{n}/{fanout}" in report["cells"]:
                continue
            row, outputs = {}, []
            for name, cls in [
                ("indexed", IndexedEvidenceLedger),
                ("reference", EvidenceLedger),
            ]:
                started = time.perf_counter()
                working = WorkingMemory.restore(copy.deepcopy(state["memory"]))
                current = cls.restore(working, copy.deepcopy(state["ledger"]))
                restored = time.perf_counter() - started
                ancestor = build(f"{n}:root", "fanout-root", kind="snapshot")
                current.apply(ancestor, ["a", "b"])
                for child in range(fanout):
                    current.apply(
                        build(
                            f"{n}:child:{child}",
                            f"fanout-child:{child}",
                            [ancestor.packet_id],
                        ),
                        ["a", "b"],
                    )
                correction = build(f"{n}:correction", "fanout-root", kind="snapshot")
                started = time.perf_counter()
                result = current.apply(correction, ["a", "b"])
                update = time.perf_counter() - started
                assert len(result["retired"]) == fanout + 1
                before = posterior(working)
                started = time.perf_counter()
                assert current.apply(correction, ["a", "b"])["replay"]
                replay = time.perf_counter() - started
                assert before == posterior(working)
                started = time.perf_counter()
                payload = json.dumps(
                    dict(memory=working.snapshot(), ledger=current.snapshot()),
                    sort_keys=True,
                )
                serialization = time.perf_counter() - started
                started = time.perf_counter()
                connection.execute(
                    "INSERT OR REPLACE INTO checkpoints VALUES (?,?)",
                    (n * 100 + fanout, payload),
                )
                connection.commit()
                write = time.perf_counter() - started
                started = time.perf_counter()
                stored = json.loads(
                    connection.execute(
                        "SELECT payload FROM checkpoints WHERE id=?",
                        (n * 100 + fanout,),
                    ).fetchone()[0]
                )
                restarted = WorkingMemory.restore(stored["memory"])
                cls.restore(restarted, stored["ledger"])
                restart = time.perf_counter() - started
                assert posterior(restarted) == before
                outputs.append(before)
                row[name] = dict(
                    update_seconds=update,
                    replay_seconds=replay,
                    restore_seconds=restored,
                    serialization_seconds=serialization,
                    sqlite_commit_seconds=write,
                    persisted_restart_seconds=restart,
                    payload_bytes=len(payload.encode()),
                    retired=len(result["retired"]),
                    work=getattr(current, "last_work", {}),
                )
            assert outputs[0].keys() == outputs[1].keys()
            drift = max(abs(outputs[0][k][0] - outputs[1][k][0]) for k in outputs[0])
            assert all(outputs[0][k][1:] == outputs[1][k][1:] for k in outputs[0])
            assert drift <= 1e-10
            report["maximum_posterior_drift"] = max(
                report["maximum_posterior_drift"], drift
            )
            report["cells"][f"{n}/{fanout}"] = dict(
                history_packets=n,
                active_dependency_fanout=fanout,
                methods=row,
                posterior_drift=drift,
            )
            save(root / "performance.json", report)
            print(
                json.dumps(dict(cell=f"{n}/{fanout}", drift=drift, methods=row)),
                flush=True,
            )
    connection.close()
    save("docs/semantic-perception/cycle-7-performance.json", report)


if __name__ == "__main__":
    run(".semantic/cycle-7")
