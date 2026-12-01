"""Opt-in single-writer packet journal with bounded replay and full checkpoints.

Only apply/activate mutations are journaled. External WorkingMemory mutation is
outside this adapter's contract; the existing worker keeps its SQLite snapshots.
"""

import json
import sqlite3
from dataclasses import asdict

from .contracts import digest
from .evidence import EvidencePacket
from .indexed_ledger import IndexedEvidenceLedger
from .memory import WorkingMemory


class JournaledEvidenceLedger(IndexedEvidenceLedger):
    def __init__(self, path, calibration_ids, checkpoint_interval=256):
        calibration_ids = list(calibration_ids)
        if checkpoint_interval < 1:
            raise ValueError("Positive checkpoint interval required")
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS head (id INTEGER PRIMARY KEY CHECK(id=1),seq INTEGER NOT NULL,hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY,previous_hash TEXT NOT NULL,hash TEXT NOT NULL,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id=1),seq INTEGER NOT NULL,chain_hash TEXT NOT NULL,state_hash TEXT NOT NULL,payload TEXT NOT NULL);
        """)
        super().__init__(WorkingMemory(), calibration_ids)
        self.checkpoint_interval = checkpoint_interval
        self.sequence = 0
        self.chain_hash = digest(["packet-journal-v1", sorted(calibration_ids)])
        self.checkpoint_sequence = 0
        self.replayed_events = 0
        self._pending = None
        self._needs_recovery = False
        self._replaying = True
        checkpoint = self.connection.execute(
            "SELECT seq,chain_hash,state_hash,payload FROM checkpoint WHERE id=1"
        ).fetchone()
        if checkpoint:
            seq, chain, checksum, payload = checkpoint
            state = json.loads(payload)
            if digest(state) != checksum:
                raise ValueError("Corrupt ledger checkpoint")
            restored = IndexedEvidenceLedger.restore(
                WorkingMemory.restore(state["memory"]), state["ledger"]
            )
            if restored.calibration_ids != set(calibration_ids):
                raise ValueError("Journal calibration differs from configured contract")
            self.__dict__.update(restored.__dict__)
            self.sequence = self.checkpoint_sequence = seq
            self.chain_hash = chain
        elif self.connection.execute("SELECT * FROM head").fetchone():
            raise ValueError("Journal is missing its initial checkpoint")
        else:
            with self.connection:
                self.connection.execute(
                    "INSERT INTO head VALUES (1,?,?)", (0, self.chain_hash)
                )
            self.checkpoint()
        for seq, previous, chain, payload in self.connection.execute(
            "SELECT seq,previous_hash,hash,payload FROM events WHERE seq>? ORDER BY seq",
            (self.sequence,),
        ).fetchall():
            event = json.loads(payload)
            if (
                seq != self.sequence + 1
                or previous != self.chain_hash
                or digest([previous, event]) != chain
            ):
                raise ValueError("Corrupt journal chain or sequence")
            if event["kind"] == "apply":
                super().apply(EvidencePacket(**event["packet"]), event["candidates"])
            elif event["kind"] == "activate":
                super().activate(event["span_id"], event["candidates"])
            else:
                raise ValueError("Unknown journal event")
            self.sequence = seq
            self.chain_hash = chain
            self.replayed_events += 1
        if self.connection.execute(
            "SELECT seq,hash FROM head WHERE id=1"
        ).fetchone() != (self.sequence, self.chain_hash):
            raise ValueError("Journal head disagrees with replay")
        self._replaying = False

    def _publish(self, transaction, retired, work):
        if not self._replaying:
            event = self._pending
            if event is None:
                raise ValueError("Mutation is outside journaled API")
            payload = json.dumps(event, sort_keys=True, allow_nan=False)
            chain = digest([self.chain_hash, event])
            sequence = self.sequence + 1
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                if self.connection.execute(
                    "SELECT seq,hash FROM head WHERE id=1"
                ).fetchone() != (self.sequence, self.chain_hash):
                    raise ValueError("Stale journal writer; reopen before updating")
                self.connection.execute(
                    "INSERT INTO events VALUES (?,?,?,?)",
                    (sequence, self.chain_hash, chain, payload),
                )
                self.connection.execute(
                    "UPDATE head SET seq=?,hash=? WHERE id=1", (sequence, chain)
                )
                self.connection.commit()
            except BaseException:
                self.connection.rollback()
                raise
            # Durable intent precedes publication. A crash here is recovered by replay.
            self.sequence = sequence
            self.chain_hash = chain
        try:
            super()._publish(transaction, retired, work)
        except BaseException:
            self._needs_recovery = True
            raise

    def apply(self, packet, candidates):
        if self._needs_recovery:
            raise ValueError("Reopen journal after interrupted publication")
        candidates = list(candidates)
        self._pending = dict(kind="apply", packet=asdict(packet), candidates=candidates)
        try:
            result = super().apply(packet, candidates)
        finally:
            self._pending = None
        if self.sequence - self.checkpoint_sequence >= self.checkpoint_interval:
            self.checkpoint()
        return result

    def activate(self, span_id, candidates):
        if self._needs_recovery:
            raise ValueError("Reopen journal after interrupted publication")
        candidates = list(candidates)
        self._pending = dict(kind="activate", span_id=span_id, candidates=candidates)
        try:
            result = super().activate(span_id, candidates)
        finally:
            self._pending = None
        if self.sequence - self.checkpoint_sequence >= self.checkpoint_interval:
            self.checkpoint()
        return result

    def checkpoint(self):
        if self._needs_recovery:
            raise ValueError("Reopen journal after interrupted publication")
        state = dict(memory=self.memory.snapshot(), ledger=self.snapshot())
        payload = json.dumps(state, sort_keys=True, allow_nan=False)
        checksum = digest(state)
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            if self.connection.execute(
                "SELECT seq,hash FROM head WHERE id=1"
            ).fetchone() != (self.sequence, self.chain_hash):
                raise ValueError("Stale checkpoint writer")
            self.connection.execute(
                "INSERT OR REPLACE INTO checkpoint VALUES (1,?,?,?,?)",
                (self.sequence, self.chain_hash, checksum, payload),
            )
            self.connection.execute("DELETE FROM events WHERE seq<=?", (self.sequence,))
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        self.checkpoint_sequence = self.sequence
        return len(payload.encode())

    def close(self):
        self.connection.close()
