"""Opt-in bounded native read batching, scoped to one guarded operation."""

import copy
import os
from contextlib import contextmanager
from .atomspace import canonical, variable as V


def key(pattern, template=None, limit=10000):
    return canonical([pattern, template, limit])


class ReadView:
    def __init__(self, space, queries, results):
        self.owner = space
        self.cache = {key(**q): value for q, value in zip(queries, results)}

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def query(self, pattern, template=None, limit=10000):
        value = key(pattern, template, limit)
        if value in self.cache:
            from .runtime_trace import emit

            emit("operation_read_reused")
            return copy.deepcopy(self.cache[value])
        return self.owner.query(pattern, template, limit)

    def apply(self, *args, **kwargs):
        # A failed/lost acknowledgement can still mean a successful native write.
        self.cache.clear()
        try:
            return self.owner.apply(*args, **kwargs)
        finally:
            self.cache.clear()


@contextmanager
def operation_reads(pipeline, message, work):
    if os.getenv("ITER_RUNTIME_V17") != "1":
        yield
        return
    mid, context, version = message.message_id, message.conversation_id, work[2]
    queries = []

    def add(pattern, template=None):
        queries.append(dict(pattern=pattern, template=template, limit=100000))

    add(["Occurrence", V("o"), mid, V("s"), V("t"), V("x")])
    add(
        [
            ",",
            ["Occurrence", V("o"), mid, V("s"), V("t"), V("x")],
            ["Proposal", V("p"), "REGISTRATION", V("o"), V("meta"), "SOURCE_ONLY"],
        ],
        [V("o"), V("meta")],
    )
    add(
        [
            ",",
            ["Proposal", V("v"), "EVIDENCE_VERSION", mid, V("p"), "ACTIVE_INPUT"],
            ["Active", V("v")],
        ],
        V("v"),
    )
    add(
        [
            ",",
            [
                "Proposal",
                V("p"),
                "SELECTION_SNAPSHOT",
                mid,
                [version, V("cv"), V("contract"), V("rows")],
                "NOT_SUPPORT",
            ],
            ["Active", V("p")],
        ],
        [V("p"), V("rows")],
    )
    add(
        [
            ",",
            ["Proposal", V("v"), "CONTEXT_VERSION", context, V("p"), "ACTIVE_INPUT"],
            ["Active", V("v")],
        ],
        V("v"),
    )
    owner = pipeline.space
    try:
        results = owner.read_batch(queries)
    except (ValueError, RuntimeError) as error:
        if "READ_BATCH_CAPACITY" not in str(error):
            raise
        # Capacity is an uncached fallback, never a partial snapshot.
        yield
        return
    pipeline.space = ReadView(owner, queries, results)
    try:
        yield
    finally:
        pipeline.space.cache.clear()
        pipeline.space = owner
