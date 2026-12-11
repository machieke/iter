"""Local Unix-socket access to one authoritative native AtomSpace process."""

from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
from pathlib import Path

from .atomspace import ARITIES, AtomSpace, canonical, variable

LIMIT = 8 * 1024 * 1024
METHODS = {"query", "apply", "stats", "pln"}


class AtomClient:
    def __init__(self, path, timeout=40):
        self.path, self.timeout = str(path), timeout

    def request(self, method, **kwargs):
        data = (canonical(dict(method=method, arguments=kwargs)) + "\n").encode()
        if len(data) > LIMIT:
            raise ValueError("Socket request exceeds bound")
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(self.timeout)
            connection.connect(self.path)
            connection.sendall(data)
            with connection.makefile("rb") as reader:
                line = reader.readline(16 * 1024 * 1024)
        if not line.endswith(b"\n"):
            raise RuntimeError("Incomplete AtomSpace response")
        response = json.loads(line)
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    def query(self, pattern, template=None, limit=10000):
        return self.request("query", pattern=pattern, template=template, limit=limit)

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

    def pln(self, context, event):
        return self.request("pln", context=context, event=event)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(40)
        try:
            line = self.rfile.readline(LIMIT + 1)
            if len(line) > LIMIT or not line.endswith(b"\n"):
                raise ValueError("Malformed or oversized request")
            request = json.loads(line)
            method, arguments = request["method"], request["arguments"]
            if (
                method not in METHODS
                or not isinstance(arguments, dict)
                or "fault" in arguments
            ):
                raise ValueError("Unsupported service operation")
            result = getattr(self.server.space, method)(**arguments)
            reply = dict(ok=True, result=result)
        except Exception as error:
            reply = dict(ok=False, error=type(error).__name__ + ": " + str(error))
        self.wfile.write((canonical(reply) + "\n").encode())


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
