"""Optional correlated runtime telemetry; never semantic evidence."""

import contextvars
import json
import os
import time

request_context = contextvars.ContextVar("native_request", default=None)


def emit(phase, **fields):
    path = os.getenv("ITER_NATIVE_TRACE")
    if not path:
        return
    record = dict(
        phase=phase,
        request_id=request_context.get(),
        pid=os.getpid(),
        observed=time.monotonic(),
        **fields,
    )
    try:
        with open(path, "a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        pass
