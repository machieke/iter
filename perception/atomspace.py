"""Actual PeTTa atom operations, safe structural transport and durable replay.

The journal is an ordered recovery log. All semantic queries and mutable state
live in the native PeTTa process, not in a parallel Python graph.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import select
import subprocess
import threading
import time
from pathlib import Path

REVISION = "ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8"
ARITIES = dict(
    Message=6,
    Occurrence=5,
    Concept=4,
    Alias=2,
    Predicate=4,
    Referent=4,
    Event=3,
    Proposition=3,
    Assertion=9,
    Evidence=3,
    Support=5,
    Active=1,
    Reference=4,
    Hypothesis=6,
    Indicator=4,
    DependsOn=2,
    Derived=6,
    Stage=3,
    Focus=4,
    Supersedes=3,
    View=5,
    Prior=4,
    Proposal=5,
    Episode=3,
    Annotation=4,
    Contains=2,
    Work=5,
    Refinement=6,
)
REMOVABLE = {"Active", "Derived", "DependsOn", "Focus", "Work"}


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def identity(kind, *parts):
    return kind + ":" + hashlib.sha256(canonical(parts).encode()).hexdigest()


def variable(name):
    if not isinstance(name, str) or not name or len(name) > 80:
        raise ValueError("Invalid query variable")
    return {"var": name}


def validate_term(term, *, query=False, depth=0):
    if depth > 32:
        raise ValueError("Term nesting limit")
    if isinstance(term, dict):
        if not query or set(term) != {"var"}:
            raise ValueError("Variables are allowed only in read-only query patterns")
        variable(term["var"])
    elif isinstance(term, list):
        if len(term) > 4096:
            raise ValueError("Expression length limit")
        for item in term:
            validate_term(item, query=query, depth=depth + 1)
    elif isinstance(term, str):
        if len(term) > 65536:
            raise ValueError("String length limit")
    elif isinstance(term, (int, float)) and not isinstance(term, bool):
        canonical(term)
    else:
        raise ValueError("Unsupported typed atom field")


def validate_atom(atom, removal=False):
    validate_term(atom)
    if (
        not isinstance(atom, list)
        or not atom
        or atom[0] not in ARITIES
        or len(atom) != ARITIES[atom[0]] + 1
    ):
        raise ValueError("Unknown atom signature or arity")
    if removal and atom[0] not in REMOVABLE:
        raise ValueError("Semantic identities and historical claims cannot be removed")
    if atom[0] == "Occurrence":
        spans = atom[3]
        if (
            not isinstance(spans, list)
            or not spans
            or any(
                not isinstance(p, list)
                or len(p) != 2
                or not all(isinstance(n, int) for n in p)
                or p[0] < 0
                or p[1] <= p[0]
                for p in spans
            )
        ):
            raise ValueError("Occurrences require exact component intervals")
    if atom[0] == "Assertion":
        if atom[5] not in {"POSITIVE", "NEGATIVE", "UNKNOWN"}:
            raise ValueError("Explicit polarity required")
        if atom[6] not in {"ASSERTED", "POSSIBLE", "BELIEF", "QUESTION", "UNKNOWN"}:
            raise ValueError("Explicit modality required")
        if atom[9] not in {"QUOTED", "UNQUOTED", "UNKNOWN"}:
            raise ValueError("Explicit quotation scope required")
        if atom[8] not in {"DIRECT", "REPORTED", "UNKNOWN"}:
            raise ValueError("Explicit attribution scope required")
    if atom[0] == "Proposition":
        expr = atom[3]
        if (
            not isinstance(expr, list)
            or len(expr) < 3
            or expr[0] != "Relation"
            or not isinstance(expr[1], str)
            or not expr[1].startswith("predicate:")
            or any(
                not isinstance(a, list)
                or len(a) != 3
                or a[0] != "Arg"
                or not isinstance(a[1], str)
                for a in expr[2:]
            )
            or len({a[1] for a in expr[2:]}) != len(expr) - 2
        ):
            raise ValueError("Typed ordered roles are required in a proposition")


class AtomSpace:
    """One native process per owned journal, serialized access and native transactions."""

    def __init__(self, directory, runtime, *, timeout=35):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.runtime = Path(runtime).resolve()
        self.timeout = timeout
        revision = subprocess.check_output(
            ["git", "-C", str(self.runtime), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(self.runtime), "status", "--porcelain"], text=True
        ).strip()
        if revision != REVISION or dirty:
            raise ValueError("A clean pinned PeTTa runtime is required")
        self.mutex = threading.RLock()
        self.lock = (self.directory / "owner.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("Another AtomSpace owner holds this journal")
        self.log_path = self.directory / "journal.jsonl"
        self.log_path.touch(exist_ok=True)
        self.stderr = (self.directory / "runtime.stderr.log").open("a")
        self.process = subprocess.Popen(
            [
                "swipl",
                "-q",
                "-s",
                str(Path(__file__).with_name("atomspace_bridge.pl")),
                "--",
                str(self.runtime),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
        )
        self.previous = "0" * 64
        self.sequence = 0
        try:
            self._read()
            for line in self.log_path.read_text().splitlines():
                record = json.loads(line)
                checksum = record.pop("checksum")
                if (
                    record["previous"] != self.previous
                    or hashlib.sha256(canonical(record).encode()).hexdigest()
                    != checksum
                ):
                    raise ValueError("Corrupt atom intent journal")
                if record["sequence"] != self.sequence + 1:
                    raise ValueError("Journal sequence mismatch")
                self._request(record["request"])
                self.previous, self.sequence = checksum, record["sequence"]
        except BaseException:
            self.close()
            raise

    def _read(self):
        if not select.select([self.process.stdout], [], [], self.timeout)[0]:
            self.process.kill()
            raise TimeoutError(
                "PeTTa response deadline; restart replays durable intents"
            )
        line = self.process.stdout.readline(16 * 1024 * 1024)
        if not line.endswith("\n"):
            raise RuntimeError("PeTTa response missing or oversized")
        value = json.loads(line)
        if not value.get("ok"):
            raise RuntimeError(value.get("error", "Runtime operation failed"))
        return value.get("result", value)

    def _request(self, request):
        from .runtime_trace import emit

        began = time.monotonic()
        encoded = canonical(request) + "\n"
        serialized = time.monotonic()
        self.process.stdin.write(encoded)
        self.process.stdin.flush()
        try:
            return self._read()
        finally:
            emit(
                "native_evaluation",
                operation=request.get("op"),
                query_head=request.get("pattern", [None])[0]
                if isinstance(request.get("pattern"), list)
                else None,
                request_bytes=len(encoded.encode()),
                serialization_seconds=serialized - began,
                execute_receive_decode_seconds=time.monotonic() - serialized,
            )

    def query(self, pattern, template=None, limit=10000):
        validate_term(pattern, query=True)
        template = pattern if template is None else template
        validate_term(template, query=True)
        if not isinstance(limit, int) or not 1 <= limit <= 100000:
            raise ValueError("Query bound required")
        with self.mutex:
            return self._request(
                dict(op="query", pattern=pattern, template=template, limit=limit)
            )

    def atoms(self, head=None):
        if head is None:
            return self.query(variable("atom"))
        n = ARITIES.get(head, 2 if head == "Delta" else None)
        if n is None:
            raise ValueError("Unknown atom type")
        return self.query([head] + [variable(str(i)) for i in range(n)])

    def read_batch(self, queries):
        """Ordered read-only snapshot, bounded by items, bytes and native deadline."""
        if not isinstance(queries, list) or not 1 <= len(queries) <= 16:
            raise ValueError("READ_BATCH_CAPACITY: one to sixteen reads required")
        if len(canonical(queries).encode()) > 65536:
            raise ValueError("READ_BATCH_CAPACITY: request exceeds 64 KiB")
        for query in queries:
            if not isinstance(query, dict) or set(query) != {
                "pattern",
                "template",
                "limit",
            }:
                raise ValueError("READ_BATCH_CONTRACT: query fields only")
            validate_term(query["pattern"], query=True)
            if query["template"] is not None:
                validate_term(query["template"], query=True)
        began = time.monotonic()
        with self.mutex:
            results, total = [], 0
            for query in queries:
                if time.monotonic() - began > 2.5:
                    raise TimeoutError("Read batch work deadline")
                old_timeout = self.timeout
                self.timeout = min(
                    old_timeout, max(0.001, 2.5 - (time.monotonic() - began))
                )
                try:
                    result = self.query(**query)
                finally:
                    self.timeout = old_timeout
                total += len(canonical(result).encode())
                if total > 4 * 1024 * 1024:
                    raise ValueError("READ_BATCH_CAPACITY: result exceeds 4 MiB")
                results.append(result)
            return results

    def apply(
        self,
        delta_id,
        add=(),
        remove=(),
        *,
        fault=None,
        require=(),
        absent=(),
        max_counts=None,
    ):
        if not isinstance(delta_id, str) or not delta_id or len(delta_id) > 1024:
            raise ValueError("A bounded string delta identity is required")
        add, remove = list(add), list(remove)
        if len(add) + len(remove) > 5000:
            raise ValueError("Delta atom bound exceeded")
        for atom in add:
            validate_atom(atom)
        for atom in remove:
            validate_atom(atom, removal=True)
        payload = dict(id=delta_id, add=add, remove=remove)
        if require or absent:
            require, absent = list(require), list(absent)
            if len(require) + len(absent) > 1024:
                raise ValueError("Transaction guard bound exceeded")
            for atom in require + absent:
                validate_term(atom, query=True)
            payload.update(require=require, absent=absent)
        if max_counts:
            if any(
                head not in ARITIES
                or not isinstance(cap, int)
                or not 1 <= cap <= 100000
                for head, cap in max_counts.items()
            ):
                raise ValueError("Invalid native count admission")
            payload["max_counts"] = [
                [head, cap] for head, cap in sorted(max_counts.items())
            ]
        checksum = identity("delta", payload)
        request = dict(op="apply", hash=checksum, **payload)
        if len(canonical(request).encode()) > 4 * 1024 * 1024:
            raise ValueError("Delta byte bound exceeded")
        with self.mutex:
            old = self.query(["Delta", delta_id, variable("hash")], variable("hash"))
            if old:
                if old != [checksum]:
                    raise ValueError(
                        "Delta identity cannot be reused for different content"
                    )
                return dict(replayed=True)
            # Native rollback probe bypasses the durable intent log deliberately.
            if fault == "rollback":
                return self._request(dict(request, fault="rollback"))
            # Validate identity conflicts in a native snapshot before admitting a durable intent.
            self._request(dict(op="validate", **payload))
            record = dict(
                sequence=self.sequence + 1, previous=self.previous, request=request
            )
            record["checksum"] = hashlib.sha256(canonical(record).encode()).hexdigest()
            journal_started = time.monotonic()
            with self.log_path.open("a") as stream:
                stream.write(canonical(record) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            from .runtime_trace import emit

            emit("native_journal", seconds=time.monotonic() - journal_started)
            self.previous, self.sequence = record["checksum"], record["sequence"]
            if fault == "after-journal":
                self.process.kill()
                raise RuntimeError("Injected interruption after durable intent")
            result = self._request(request)
            if self.query(["Delta", delta_id, checksum]) != [
                ["Delta", delta_id, checksum]
            ]:
                raise RuntimeError("Native commit readback failed")
            return result

    def stats(self):
        with self.mutex:
            return self._request(dict(op="stats"))

    def answer_page(self, options):
        from .answer_transport import page

        return page(self, options)

    def pln(self, context, event):
        with self.mutex:
            return self._request(dict(op="pln", context=context, event=event))

    def close(self):
        if getattr(self, "process", None) is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout, self.stderr):
                stream.close()
        if getattr(self, "lock", None) is not None and not self.lock.closed:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
