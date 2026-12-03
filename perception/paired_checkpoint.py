"""Atomic exact-pair checkpoints with immutable identities and cumulative deadlines."""

import copy
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .contracts import digest


def checksum(values):
    h = hashlib.sha256(digest([values.dtype.str, values.shape]).encode())
    h.update(values.tobytes())
    return h.hexdigest()


class PairedCheckpoint:
    def __init__(self, root, identity, *, now=None):
        identity = copy.deepcopy(identity)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (
            len(set(identity["pair_ids"])) != len(identity["pair_ids"])
            or len(identity["models"]) != 2
            or len(set(identity["models"])) != 2
        ):
            raise ValueError(
                "Two independent model identities and exact unique pair IDs required"
            )
        if (
            type(identity["width"]) is not int
            or identity["width"] < 1
            or identity["budget_seconds"] <= 0
            or not np.isfinite(identity["budget_seconds"])
            or np.dtype(identity["precision"]).kind != "f"
        ):
            raise ValueError(
                "Positive exact native width and cumulative budget required"
            )
        path = self.root / "identity.json"
        if path.exists():
            state = json.loads(path.read_text())
            if state["identity"] != identity:
                raise ValueError(
                    "Resuming cannot change pairs, models, width, precision or budget"
                )
            if (
                state["deadline_epoch"]
                != state["start_epoch"] + identity["budget_seconds"]
            ):
                raise ValueError("Cumulative checkpoint deadline was altered")
        else:
            if list(self.root.glob("shard-*")):
                raise ValueError(
                    "Missing original identity; orphaned shards cannot reset a budget"
                )
            start = time.time() if now is None else now
            state = dict(
                identity=identity,
                start_epoch=start,
                deadline_epoch=start + identity["budget_seconds"],
            )
            with path.open("x") as f:
                json.dump(state, f, sort_keys=True, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            directory = os.open(self.root, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        self.state = state
        self.identity = identity
        self.verify()

    def verify(self):
        seen = {m: set() for m in self.identity["models"]}
        for path in sorted(self.root.glob("shard-*.json")):
            record = json.loads(path.read_text())
            model = record["model"]
            if path.stem != "shard-" + digest(
                [model, record["pair_ids"], record["checksum"]]
            ):
                raise ValueError("Checkpoint model/pair/checksum binding changed")
            if record["array"] != path.with_suffix(".npy").name:
                raise ValueError("Invalid checkpoint array path")
            values = np.load(self.root / record["array"], allow_pickle=False)
            if model not in seen or values.shape != (
                len(record["pair_ids"]),
                self.identity["width"],
            ):
                raise ValueError("Checkpoint shape/model mismatch")
            if (
                checksum(values) != record["checksum"]
                or str(values.dtype) != self.identity["precision"]
            ):
                raise ValueError("Checkpoint checksum or precision mismatch")
            if (
                not np.isfinite(values).all()
                or len(set(record["pair_ids"])) != len(record["pair_ids"])
                or seen[model] & set(record["pair_ids"])
                or not set(record["pair_ids"]) <= set(self.identity["pair_ids"])
            ):
                raise ValueError("Invalid, duplicate or unregistered checkpoint pairs")
            seen[model].update(record["pair_ids"])
        return seen

    def put(self, model, pair_ids, values, *, now=None):
        with (self.root / "writer.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return self._put(model, pair_ids, values, now=now)

    def _put(self, model, pair_ids, values, *, now=None):
        current = time.time() if now is None else now
        if current >= self.state["deadline_epoch"]:
            raise TimeoutError(
                "Cumulative checkpoint deadline expired; resume never resets it"
            )
        completed = self.verify()
        if (
            model not in completed
            or completed[model] & set(pair_ids)
            or len(set(pair_ids)) != len(pair_ids)
            or not set(pair_ids) <= set(self.identity["pair_ids"])
        ):
            raise ValueError("Exact immutable model/pair shard required")
        values = np.asarray(values)
        if (
            values.shape != (len(pair_ids), self.identity["width"])
            or str(values.dtype) != self.identity["precision"]
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Native checkpoint width/precision/finite contract differs"
            )
        value_hash = checksum(values)
        name = "shard-" + digest([model, pair_ids, value_hash])
        array = self.root / (name + ".npy")
        temporary = array.with_suffix(".tmp")
        with temporary.open("xb") as f:
            np.save(f, values, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(array)
        record = dict(
            model=model,
            pair_ids=list(pair_ids),
            array=array.name,
            checksum=value_hash,
            completed_epoch=current,
        )
        path = self.root / (name + ".json")
        temp = path.with_suffix(".pending")
        with temp.open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
        directory = os.open(self.root, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return value_hash

    def complete_stage(self, pair_ids):
        if not pair_ids or list(pair_ids) != self.identity["pair_ids"][: len(pair_ids)]:
            raise ValueError("Stages must preserve exact registered nested pair order")
        completed = self.verify()
        if not all(set(pair_ids) <= completed[m] for m in self.identity["models"]):
            raise ValueError("Partial shards are not a completed paired stage")
        return dict(
            pair_count=len(pair_ids),
            pair_ids_hash=digest(pair_ids),
            models=list(self.identity["models"]),
            width=self.identity["width"],
            complete=True,
            deadline_epoch=self.state["deadline_epoch"],
        )
