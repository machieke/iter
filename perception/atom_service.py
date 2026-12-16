"""Local Unix-socket access to one authoritative native AtomSpace process."""

from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import time
import uuid
import sys
from pathlib import Path

from .atomspace import ARITIES, AtomSpace, canonical, variable
from .runtime_trace import emit, request_context

LIMIT = 8 * 1024 * 1024
METHODS = {"query", "apply", "stats", "pln", "answer_page", "read_batch"}


class AtomClient:
    def __init__(self, path, timeout=40, *, deadline=None, trace=None):
        self.path, self.timeout = str(path), timeout
        self.deadline, self.trace = deadline, trace

    def request(self, method, **kwargs):
        started = time.monotonic()
        remaining = (
            self.timeout
            if self.deadline is None
            else min(self.timeout, self.deadline - started)
        )
        if remaining <= 0:
            raise TimeoutError("Aggregate native RPC budget exhausted")
        request_id = uuid.uuid4().hex
        data = (
            canonical(dict(method=method, arguments=kwargs, trace_id=request_id)) + "\n"
        ).encode()
        serialized = time.monotonic()
        connected = sent = received = serialized
        chunks = bytearray()
        if len(data) > LIMIT:
            raise ValueError("Socket request exceeds bound")
        end = started + remaining
        ok = False
        error = None
        try:
            with socket.socket(socket.AF_UNIX) as connection:

                def budget():
                    left = end - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("Aggregate native RPC budget exhausted")
                    connection.settimeout(left)

                budget()
                connection.connect(self.path)
                connected = time.monotonic()
                budget()
                connection.sendall(data)
                sent = time.monotonic()
                chunks = bytearray()
                while not chunks.endswith(b"\n"):
                    budget()
                    part = connection.recv(min(65536, 16 * 1024 * 1024 - len(chunks)))
                    if not part:
                        raise RuntimeError("Incomplete AtomSpace response")
                    chunks.extend(part)
                    if len(chunks) >= 16 * 1024 * 1024:
                        raise RuntimeError("Oversized AtomSpace response")
            received = time.monotonic()
            response = json.loads(chunks)
            if not response["ok"]:
                raise RuntimeError(response["error"])
            ok = True
            return response["result"]
        except Exception as failure:
            error = type(failure).__name__
            raise
        finally:
            if self.trace:
                self.trace(
                    dict(
                        phase="native_rpc",
                        request_id=request_id,
                        method=method,
                        started=started,
                        seconds=time.monotonic() - started,
                        ok=ok,
                        error=error,
                        operation_id=getattr(self, "current_operation", None),
                        callsite=[
                            f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_code.co_name}:{frame.f_lineno}"
                            for frame in _callers()
                        ],
                        request_bytes=len(data),
                        response_bytes=len(chunks),
                        serialization_seconds=serialized - started,
                        connect_seconds=connected - serialized,
                        send_seconds=sent - connected,
                        receive_seconds=received - sent,
                        decode_seconds=time.monotonic() - received,
                        query_head=kwargs.get("pattern", [None])[0]
                        if isinstance(kwargs.get("pattern"), list)
                        else None,
                    )
                )

    def query(self, pattern, template=None, limit=10000):
        return self.request("query", pattern=pattern, template=template, limit=limit)

    def read_batch(self, queries):
        return self.request("read_batch", queries=queries)

    def atoms(self, head=None):
        if head is None:
            return self.query(variable("atom"))
        n = ARITIES.get(head, 2 if head == "Delta" else None)
        if n is None:
            raise ValueError("Unknown atom type")
        return self.query([head] + [variable(str(i)) for i in range(n)])

    def apply(
        self, delta_id, add=(), remove=(), *, require=(), absent=(), max_counts=None
    ):
        return self.request(
            "apply",
            delta_id=delta_id,
            add=list(add),
            remove=list(remove),
            require=list(require),
            absent=list(absent),
            max_counts=max_counts,
        )

    def stats(self):
        return self.request("stats")

    def answer_page(self, options):
        return self.request("answer_page", options=options)

    def pln(self, context, event):
        return self.request("pln", context=context, event=event)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        began = time.monotonic()
        token = None
        self.connection.settimeout(40)
        try:
            line = self.rfile.readline(LIMIT + 1)
            if len(line) > LIMIT or not line.endswith(b"\n"):
                raise ValueError("Malformed or oversized request")
            request = json.loads(line)
            token = request_context.set(request.get("trace_id"))
            method, arguments = request["method"], request["arguments"]
            if (
                method not in METHODS
                or not isinstance(arguments, dict)
                or "fault" in arguments
            ):
                raise ValueError("Unsupported service operation")
            waiting = time.monotonic()
            with self.server.space.mutex:
                acquired = time.monotonic()
                result = getattr(self.server.space, method)(**arguments)
            emit(
                "native_server",
                method=method,
                request_bytes=len(line),
                receive_decode_seconds=waiting - began,
                lock_wait_seconds=acquired - waiting,
                execution_seconds=time.monotonic() - acquired,
            )
            reply = dict(ok=True, result=result)
        except Exception as error:
            reply = dict(ok=False, error=type(error).__name__ + ": " + str(error))
        self.wfile.write((canonical(reply) + "\n").encode())
        if token is not None:
            request_context.reset(token)


def _callers():
    frame = sys._getframe(2)
    for _ in range(5):
        if frame is None:
            break
        yield frame
        frame = frame.f_back


class AtomServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, path, space):
        self.space, self.path = space, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A stale socket is removed only after exclusive ownership of the journal.
        if self.path.exists():
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.connect(str(self.path))
                except ConnectionRefusedError:
                    self.path.unlink()
                else:
                    raise RuntimeError("An AtomSpace socket is already serving")
        super().__init__(str(self.path), Handler)
        os.chmod(self.path, 0o600)

    def server_close(self):
        super().server_close()
        self.path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    with AtomSpace(args.directory, args.runtime) as space:
        with AtomServer(args.socket, space) as server:
            server.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
