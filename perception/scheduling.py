"""Deadline and cancellation enforcement, including non-cooperative native model calls."""

from __future__ import annotations

import asyncio
import multiprocessing
import time
from dataclasses import dataclass, field


class BudgetExhausted(Exception):
    pass


@dataclass
class Budget:
    seconds: float = 30
    max_operations: int = 4
    cancelled: object = field(default_factory=asyncio.Event)
    started: float = field(default_factory=time.monotonic)
    operations: int = 0

    def __post_init__(self):
        if self.seconds <= 0 or self.max_operations < 0:
            raise ValueError("Invalid computational budget")

    @property
    def remaining(self):
        return max(0.0, self.seconds - (time.monotonic() - self.started))

    def check(self):
        if self.cancelled.is_set():
            raise asyncio.CancelledError()
        if self.remaining <= 0:
            raise BudgetExhausted("deadline")

    def reserve(self):
        self.check()
        if self.operations >= self.max_operations:
            raise BudgetExhausted("operation budget")
        self.operations += 1


def priority(
    expected_information_gain,
    relevance,
    cost,
    urgency=1.0,
    consequences=1.0,
    reliability=1.0,
):
    if cost <= 0:
        raise ValueError("Cost must be positive")
    return (
        max(0, expected_information_gain)
        * relevance
        * urgency
        * consequences
        * reliability
        / cost
    )


def _serve(connection, component):
    try:
        while True:
            command = connection.recv()
            if command is None:
                return
            method, args = command
            try:
                result = getattr(component, method)(*args)
                connection.send((True, result))
            except Exception as error:
                connection.send((False, type(error).__name__ + ": " + str(error)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class ProcessRunner:
    """One cached component per child process; timeout kills it, a later job reloads it."""

    def __init__(self):
        self.workers = {}

    def _stop(self, key):
        process, connection = self.workers.pop(key)
        if process.is_alive():
            process.terminate()
        process.join(timeout=0.2)
        if process.is_alive():
            process.kill()
            process.join(timeout=0.2)
        connection.close()

    async def call(self, component, method, args, budget):
        budget.reserve()
        key = id(component)
        if key not in self.workers:
            context = multiprocessing.get_context("spawn")
            parent, child = context.Pipe()
            process = context.Process(
                target=_serve, args=(child, component), daemon=True
            )
            process.start()
            child.close()
            self.workers[key] = process, parent
        process, connection = self.workers[key]
        try:
            connection.send((method, args))
            while not connection.poll():
                budget.check()
                if not process.is_alive():
                    raise RuntimeError("Perception component process exited")
                await asyncio.sleep(min(0.01, budget.remaining))
            budget.check()
            ok, result = connection.recv()
            if not ok:
                raise RuntimeError(result)
            return result
        except BaseException:
            self._stop(key)
            raise

    def close(self):
        for key in list(self.workers):
            self._stop(key)
