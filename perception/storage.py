"""Local SQLite adapter. Channel ingress needs only the Python standard library."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .contracts import Message, digest, record, uid


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class SQLiteStore:
    def __init__(self, path, timeout=1.0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), timeout=timeout)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                conversation TEXT NOT NULL, payload TEXT NOT NULL, content_hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                message_id TEXT PRIMARY KEY REFERENCES messages(id), status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, lease_until REAL NOT NULL DEFAULT 0,
                lease_token TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS updates (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT NOT NULL,
                conversation TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS states (conversation TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation,seq);
            CREATE INDEX IF NOT EXISTS updates_conversation ON updates(conversation,seq);
        """)
        version = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if version and version[0] != "1":
            raise ValueError("Unsupported perception database schema")
        self.connection.execute(
            "INSERT OR IGNORE INTO metadata VALUES ('schema_version','1')"
        )
        self.connection.commit()

    def enqueue(self, message):
        payload = dumps(record(message))
        with self.connection:
            old = self.connection.execute(
                "SELECT payload FROM messages WHERE id=?", (message.message_id,)
            ).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError("Message identifiers are immutable")
                return False
            self.connection.execute(
                "INSERT INTO messages(id,conversation,payload,content_hash) VALUES (?,?,?,?)",
                (
                    message.message_id,
                    message.conversation_id,
                    payload,
                    digest(message.content),
                ),
            )
            self.connection.execute(
                "INSERT INTO jobs(message_id,status) VALUES (?,'pending')",
                (message.message_id,),
            )
        return True

    def claim(self, lease_seconds=60, max_attempts=3):
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            self.connection.execute(
                "UPDATE jobs SET status='failed',error='retry limit after worker interruption' WHERE status='running' AND lease_until<? AND attempts>=?",
                (time.time(), max_attempts),
            )
            row = self.connection.execute(
                """
                SELECT m.payload,j.message_id FROM jobs j JOIN messages m ON m.id=j.message_id
                WHERE (j.status='pending' OR (j.status='running' AND j.lease_until<?))
                AND j.attempts<? ORDER BY m.seq LIMIT 1
            """,
                (time.time(), max_attempts),
            ).fetchone()
            if not row:
                self.connection.commit()
                return None
            token = uid("lease")
            self.connection.execute(
                "UPDATE jobs SET status='running',attempts=attempts+1,lease_until=?,lease_token=? WHERE message_id=?",
                (time.time() + lease_seconds, token, row["message_id"]),
            )
            self.connection.commit()
            return Message(**json.loads(row["payload"])), token
        except BaseException:
            self.connection.rollback()
            raise

    def finish(self, message_id, token, error=None):
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE jobs SET status=?,error=?,lease_until=0 WHERE message_id=? AND lease_token=? AND status='running'",
                ("failed" if error else "done", error, message_id, token),
            )
            if cursor.rowcount != 1:
                raise ValueError("Lost or invalid job lease")

    def recent(self, message, limit=8):
        rows = self.connection.execute(
            """
            SELECT payload FROM messages WHERE conversation=? AND seq <
            (SELECT seq FROM messages WHERE id=?) ORDER BY seq DESC LIMIT ?
        """,
            (message.conversation_id, message.message_id, limit),
        ).fetchall()
        return [Message(**json.loads(row[0])) for row in reversed(rows)]

    def save_update(self, message, update, state):
        # Snapshot and publication are one transaction; crash recovery never loses evidence state.
        with self.connection:
            self.connection.execute(
                "INSERT INTO updates(message_id,conversation,payload) VALUES (?,?,?)",
                (message.message_id, message.conversation_id, dumps(record(update))),
            )
            self.connection.execute(
                "INSERT INTO states VALUES (?,?) ON CONFLICT(conversation) DO UPDATE SET payload=excluded.payload",
                (message.conversation_id, dumps(state)),
            )

    def load_state(self, conversation):
        row = self.connection.execute(
            "SELECT payload FROM states WHERE conversation=?", (conversation,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def latest(self, conversation, limit=5):
        rows = self.connection.execute(
            """
            SELECT payload FROM updates WHERE seq IN (
                SELECT MAX(seq) FROM updates WHERE conversation=? GROUP BY message_id
            ) ORDER BY seq DESC LIMIT ?
        """,
            (conversation, limit),
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def status(self):
        return {
            row[0]: row[1]
            for row in self.connection.execute(
                "SELECT status,COUNT(*) FROM jobs GROUP BY status"
            )
        }

    def close(self):
        self.connection.close()
