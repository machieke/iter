"""Resumable exact-input candidate scores and unchanged native representation views."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.candidate import Candidate, CandidateRequest, LocalCandidateScorer
from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_visibility import make_encoder
from .cycle7_corpus import load
from .cycle7_resources import check_lease

MODES = {0: "final-token", 1: "native-layer12-first", 2: "native"}


class Data:
    def __init__(self, root, final=False):
        self.root = Path(root)
        self.rows, self.inventory = load(root, final)
        self.items = self.rows + self.inventory
        self.input_hash = digest(
            [[r["id"], r["text"], r["start"], r["end"]] for r in self.items]
        )
        self.lookup = {p["id"]: i for i, p in enumerate(self.inventory)}
        self.aliases = defaultdict(list)
        for i, p in enumerate(self.inventory):
            for alias in p["aliases"]:
                self.aliases[alias].append(i)
        self.pairs = [
            (i, self.lookup[c])
            for i, r in enumerate(self.rows)
            for c in r["candidates"]
        ]
        self.pair_rows = defaultdict(list)
        for i, (r, p) in enumerate(self.pairs):
            self.pair_rows[r].append((i, p))


class PairCache:
    def __init__(
        self, data, model, template, writable=False, namespace="candidate-scores"
    ):
        self.data = data
        if namespace not in {"candidate-scores", "global-candidate-scores"}:
            raise ValueError("Unknown candidate cache namespace")
        self.path = data.root / namespace / f"{model}-{template}"
        scorer = LocalCandidateScorer(
            data.root / "models" / str(model),
            template=template,
            kind="nli" if model == 1 else "relevance",
        )
        self.identity = dict(
            scorer_id=scorer.scorer_id,
            capabilities=scorer.capabilities(),
            input_hash=data.input_hash,
            candidate_definition_hash=digest(
                [[p["id"], p["definition"]] for p in data.inventory]
            ),
            pairs_hash=digest(data.pairs),
            shape=[len(data.pairs), 3],
            dtype="float64",
        )
        metadata = self.path / "identity.json"
        if metadata.exists():
            if json.loads(metadata.read_text()) != self.identity:
                raise ValueError("Candidate cache identity mismatch")
        elif writable:
            self.path.mkdir(parents=True, exist_ok=True)
            save(metadata, self.identity)
        else:
            raise FileNotFoundError(metadata)
        self.values = np.lib.format.open_memmap(
            self.path / "scores.npy",
            mode=(
                ("r+" if (self.path / "scores.npy").exists() else "w+")
                if writable
                else "r"
            ),
            dtype="float64",
            shape=(len(data.pairs), 3),
        )
        self.valid = np.lib.format.open_memmap(
            self.path / "valid.npy",
            mode=(
                ("r+" if (self.path / "valid.npy").exists() else "w+")
                if writable
                else "r"
            ),
            dtype="bool",
            shape=(len(data.pairs),),
        )
        self.completed = set()
        self.writable = writable
        for path in sorted(self.path.glob("shard-*.json")):
            info = json.loads(path.read_text())
            ids = info["ids"]
            if (
                hashlib.sha256(
                    self.values[ids].tobytes() + self.valid[ids].tobytes()
                ).hexdigest()
                != info["sha256"]
            ):
                raise ValueError("Candidate shard checksum mismatch")
            if self.completed.intersection(ids):
                raise ValueError("Overlapping immutable candidate shards")
            self.completed.update(ids)

    def put(self, ids, results, seconds):
        if not self.writable or self.completed.intersection(ids):
            raise ValueError("Invalid candidate cache write")
        assert len(ids) == len(results)
        failed = []
        for i, s in zip(ids, results):
            r, p = self.data.pairs[i]
            row = self.data.rows[r]
            proto = self.data.inventory[p]
            request = CandidateRequest(
                row["id"],
                row["text"],
                row["start"],
                row["end"],
                row["surface"],
                Candidate(proto["id"], proto["definition"]),
            )
            if (
                s.input_hash != request.input_hash
                or s.scorer_id != self.identity["scorer_id"]
            ):
                raise ValueError("Returned candidate score identity mismatch")
            self.valid[i] = s.compatibility is not None
            self.values[i] = [
                s.compatibility or 0,
                s.contradiction or 0,
                s.neutral or 0,
            ]
            if s.truncated:
                failed.append(i)
        self.values.flush()
        self.valid.flush()
        checksum = hashlib.sha256(
            self.values[ids].tobytes() + self.valid[ids].tobytes()
        ).hexdigest()
        save(
            self.path / f"shard-{len(self.completed):08d}.json",
            dict(ids=ids, sha256=checksum, seconds=seconds, failed_over_budget=failed),
        )
        self.completed.update(ids)


def candidates(root, model, template, phase):
    data = Data(root)
    deadline, lease = check_lease(root)
    cache = PairCache(data, model, template, True)
    scorer = LocalCandidateScorer(
        data.root / "models" / str(model),
        template=template,
        kind="nli" if model == 1 else "relevance",
        threads=4,
        batch_size=32,
        inference_deadline=deadline,
        heartbeat=lease,
        cache_size=0,
    )
    ids = [
        i
        for i, (r, _) in enumerate(data.pairs)
        if (phase == "full" or data.rows[r]["split"] != "final")
        and i not in cache.completed
    ]
    ids.sort(
        key=lambda i: (
            len(data.rows[data.pairs[i][0]]["text"])
            + len(data.inventory[data.pairs[i][1]]["definition"]),
            i,
        )
    )
    for begin in range(0, len(ids), 256):
        check_lease(root)
        part = ids[begin : begin + 256]
        requests = []
        for i in part:
            r, p = data.pairs[i]
            row = data.rows[r]
            proto = data.inventory[p]
            requests.append(
                CandidateRequest(
                    row["id"],
                    row["text"],
                    row["start"],
                    row["end"],
                    row["surface"],
                    Candidate(proto["id"], proto["definition"]),
                )
            )
        start = time.perf_counter()
        values = scorer.score_batch(requests)
        seconds = time.perf_counter() - start
        cache.put(part, values, seconds)
        print(
            json.dumps(
                dict(
                    model=model,
                    template=template,
                    phase=phase,
                    completed=len(cache.completed),
                    remaining=max(0, len(ids) - begin - 256),
                    seconds=seconds,
                )
            ),
            flush=True,
        )
    save(
        data.root / f"candidate-{model}-{template}-{phase}.json",
        dict(
            status="COMPLETED",
            identity=cache.identity,
            completed_pairs=len(cache.completed),
            failed_over_budget=int((~cache.valid[list(cache.completed)]).sum()),
            forward_calls=scorer.forward_passes,
            scope="Raw compatibility only; no final labels loaded",
        ),
    )


def native(root, model, phase):
    data = Data(root)
    deadline, _ = check_lease(root)
    mode = MODES[model]
    cache = Cache(data, model, mode, writable=True)
    from .cycle6_extract import Data as PreviousData

    previous = PreviousData(".semantic/cycle-6")
    previous_cache = Cache(previous, model, mode)
    if {k: v for k, v in previous_cache.identity.items() if k != "input_hash"} != {
        k: v for k, v in cache.identity.items() if k != "input_hash"
    }:
        raise ValueError("Prototype reuse representation identity mismatch")
    old_requests = {
        (r["text"], r["start"], r["end"]): i
        for i, r in enumerate(previous.items)
        if i >= len(previous.rows)
    }
    reuse = [
        (i, old_requests[(r["text"], r["start"], r["end"])])
        for i, r in enumerate(data.items)
        if i >= len(data.rows)
        and i not in cache.completed
        and (r["text"], r["start"], r["end"]) in old_requests
    ]
    for begin in range(0, len(reuse), 64):
        chunk = reuse[begin : begin + 64]
        cache.put(
            [i for i, j in chunk],
            previous_cache.get([j for i, j in chunk]),
            dict(
                kind="exact prior document request reuse",
                source=previous_cache.identity,
                role="document",
            ),
        )
    del previous_cache, previous
    failure_path = cache.path / "failed-inputs.json"
    failures = json.loads(failure_path.read_text()) if failure_path.exists() else {}
    encoder = make_encoder(
        ".semantic/cycle-4",
        model,
        mode,
        threads=3 if model == 0 else 4,
        batch_size=16 if model == 0 else 32,
    )
    encoder.backend.inference_deadline = deadline
    parity = json.loads(
        Path("docs/semantic-perception/cycle-5-encoder-diagnostics-1.json").read_text()
    )
    encoder.backend.early_exit = model == 1 and parity.get("early_exit", {}).get(
        "validated", False
    )
    groups = [
        ("document", list(range(len(data.rows), len(data.items)))),
        ("query", [i for i, r in enumerate(data.rows) if r["split"] != "final"]),
    ]
    if phase == "full":
        groups.append(
            ("query", [i for i, r in enumerate(data.rows) if r["split"] == "final"])
        )

    def encode(ids, role):
        check_lease(root)
        try:
            values = encoder.encode_records([data.items[i] for i in ids], role=role)[0]
        except ValueError as error:
            if not any(
                x in str(error).casefold() for x in ("budget", "exceed", "truncat")
            ):
                raise
            if len(ids) > 1:
                middle = len(ids) // 2
                encode(ids[:middle], role)
                encode(ids[middle:], role)
                return
            failures[str(ids[0])] = str(error)
            save(failure_path, failures)
            return
        cache.put(
            ids,
            values,
            dict(
                kind="cycle7-new-input-forward",
                role=role,
                threads=encoder.backend.threads,
                forward_calls_cumulative=encoder.forward_passes,
                tokens_cumulative=encoder.tokens,
            ),
        )

    for role, indices in groups:
        ids = [
            i for i in indices if i not in cache.completed and str(i) not in failures
        ]
        ids.sort(key=lambda i: (len(data.items[i]["text"]), i))
        for begin in range(0, len(ids), 64):
            started = time.perf_counter()
            encode(ids[begin : begin + 64], role)
            print(
                json.dumps(
                    dict(
                        model=model,
                        role=role,
                        phase=phase,
                        completed=len(cache.completed),
                        remaining=max(0, len(ids) - begin - 64),
                        seconds=time.perf_counter() - started,
                        failed=len(failures),
                    )
                ),
                flush=True,
            )
    save(
        data.root / f"native-{model}-{phase}.json",
        dict(
            status="COMPLETED",
            identity=cache.identity,
            completed=len(cache.completed),
            failed_input_ids=failures,
            forward_calls=encoder.forward_passes,
            tokens=encoder.tokens,
            existing_weights_reused=True,
            new_inputs_encoded=True,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--model", type=int, required=True)
    p.add_argument("--phase", choices=["selection", "full"], required=True)
    p.add_argument("--kind", choices=["candidates", "native"], required=True)
    p.add_argument("--template", default="json")
    a = p.parse_args()
    if a.kind == "native":
        native(a.root, a.model, a.phase)
    else:
        candidates(a.root, a.model, a.template, a.phase)
