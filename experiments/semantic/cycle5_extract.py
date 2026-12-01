"""Exact-input resumable caches, development selection, and bounded extraction."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle3_corpus import nested_order
from .cycle4_corpus import save
from .cycle4_fit import Data as OldData
from .cycle5_corpus import load
from .cycle5_visibility import make_encoder


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.rows, self.inventory = load(root)
        self.items = self.rows + self.inventory
        self.input_hash = digest(
            [[r["id"], r["text"], r["start"], r["end"]] for r in self.items]
        )
        self.train = np.array(
            [i for i, r in enumerate(self.rows) if r["split"] == "train"]
        )
        self.orders = {}
        self.aliases = defaultdict(list)
        for i, p in enumerate(self.inventory):
            for alias in p["aliases"]:
                self.aliases[alias.casefold()].append(i)

    def order(self, seed):
        if seed not in self.orders:
            self.orders[seed] = self.train[
                nested_order([self.rows[i] for i in self.train], seed)
            ]
        return self.orders[seed]

    def split(self, name):
        return [i for i, r in enumerate(self.rows) if r["split"] == name]


class Cache:
    def __init__(self, data, model, mode, old_root=".semantic/cycle-4", writable=False):
        self.data, self.model, self.mode = data, model, mode
        encoder = make_encoder(old_root, model, mode)
        self.identity = dict(
            input_hash=data.input_hash,
            model=model,
            mode=mode,
            contract=asdict(encoder.contract),
            space=asdict(encoder.space),
            space_id=encoder.space.space_id,
            access=asdict(encoder.access),
            query_instruction=encoder.contract.instruction,
            document_instruction="",
            dtype="float32",
        )
        self.path = data.root / "vectors" / f"{model}-{mode}"
        meta = self.path / "identity.json"
        if meta.exists():
            if json.loads(meta.read_text()) != self.identity:
                raise ValueError("Cache identity differs from exact inputs or contract")
        elif writable:
            self.path.mkdir(parents=True, exist_ok=True)
            save(meta, self.identity)
        else:
            raise FileNotFoundError(meta)
        array_path = self.path / "vectors.npy"
        self.array = np.lib.format.open_memmap(
            array_path,
            mode=("r+" if array_path.exists() else "w+") if writable else "r",
            dtype=np.float32,
            shape=(len(data.items), encoder.contract.output_width),
        )
        self.completed = set()
        for shard in sorted(self.path.glob("shard-*.json")):
            info = json.loads(shard.read_text())
            if (
                hashlib.sha256(self.array[info["ids"]].tobytes()).hexdigest()
                != info["sha256"]
            ):
                raise ValueError("Completed representation shard checksum mismatch")
            self.completed.update(info["ids"])
        self.writable = writable

    def put(self, ids, values, provenance):
        ids = list(map(int, ids))
        if (
            not self.writable
            or len(ids) != len(set(ids))
            or self.completed.intersection(ids)
        ):
            raise ValueError("Cache writes must be new unique observations")
        values = np.asarray(values, dtype=np.float32)
        if (
            values.shape != (len(ids), self.array.shape[1])
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid cache values")
        self.array[ids] = values
        self.array.flush()
        save(
            self.path / f"shard-{digest(ids)}.json",
            dict(
                ids=ids,
                sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                provenance=provenance,
            ),
        )
        self.completed.update(ids)

    def get(self, ids):
        ids = list(map(int, ids))
        if not self.completed.issuperset(ids):
            raise ValueError(f"Unextracted rows requested in {self.model}:{self.mode}")
        return np.asarray(self.array[ids])

    def reuse(self, old):
        if not self.mode.startswith("native"):
            return 0
        layer_pool = [
            self.identity["contract"]["layer"],
            self.identity["contract"]["pooling"],
        ]
        meta = old.meta[self.model]
        phase = "full"
        if layer_pool not in meta["views"]:
            phase = "pilot"
            meta = json.loads((old.root / f"pilot-{self.model}.json").read_text())
        if layer_pool not in meta["views"]:
            return 0
        view = meta["views"].index(layer_pool)
        if meta["contracts"][view] != self.identity["contract"]:
            raise ValueError("Cannot rebind incompatible prior native representation")
        expected = digest(
            [
                old.extraction_items_hash,
                meta["contracts"],
                meta["ids"],
                phase,
                "float32-cache-v2",
            ]
        )
        if meta["cache_key"] != expected:
            raise ValueError("Prior input cache binding mismatch")
        a = np.load(meta["array"], mmap_mode="r")
        positions = (
            {x: i for i, x in enumerate(meta["ids"])}
            if meta.get("compact")
            else {x: x for x in meta["ids"]}
        )
        pairs = []
        for i, r in enumerate(self.data.items):
            if i in self.completed:
                continue
            previous = r.get("prior_index")
            if i >= len(self.data.rows):
                previous = len(old.rows) + i - len(self.data.rows)
            if previous not in positions:
                continue
            source = (
                old.rows[previous]
                if previous < len(old.rows)
                else old.inventory[previous - len(old.rows)]
            )
            if any(source[k] != r[k] for k in ("id", "text", "start", "end")):
                raise ValueError("Native cache reuse input mismatch")
            pairs.append((i, positions[previous]))
        for start in range(0, len(pairs), 2048):
            part = pairs[start : start + 2048]
            self.put(
                [i for i, _ in part],
                a[view, [j for _, j in part]],
                dict(
                    kind="verified-cycle4-native-rebinding",
                    phase=phase,
                    original_cache_key=meta["cache_key"],
                    view=view,
                    new_contract_adds_capabilities_only=True,
                ),
            )
        return len(pairs)


def deadline(root, model):
    path = Path(root) / ("highwidth-tier.json" if model >= 3 else "primary-tier.json")
    return datetime.fromisoformat(json.loads(path.read_text())["deadline"]).timestamp()


def extract(data, caches, ids, role, end, old_root, backend=None, batch_size=32):
    """Share native hidden states across eligible layers; readouts remain separate."""
    if not caches:
        return backend
    native = all(c.mode.startswith("native") for c in caches)
    if len(caches) > 1 and not native:
        for cache in caches:
            backend = extract(
                data, [cache], ids, role, end, old_root, backend, batch_size
            )
        return backend
    needed = [int(i) for i in ids if any(int(i) not in c.completed for c in caches)]
    grouped = defaultdict(list)
    for i in needed:
        grouped[data.items[i]["text"] if native else str(i)].append(i)
    groups = sorted(
        grouped.values(), key=lambda g: (len(data.items[g[0]]["text"]), g[0])
    )
    enc = make_encoder(
        old_root,
        caches[0].model,
        caches[0].mode,
        batch_size=batch_size,
        backend=backend,
    )
    enc.backend.batch_size = batch_size
    enc.backend.inference_deadline = end
    views = [
        (c.identity["contract"]["layer"], c.identity["contract"]["pooling"])
        for c in caches
    ]
    parity_path = data.root / f"encoder-diagnostics-{caches[0].model}.json"
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else {}
    enc.backend.early_exit = bool(
        native
        and caches[0].model == 1
        and max(layer for layer, _ in views) == 12
        and parity.get("early_exit", {}).get("validated")
        and parity.get("early_exit", {}).get("layer") == 12
    )
    for start in range(0, len(groups), 64):
        if time.time() >= end:
            raise TimeoutError(
                "Fixed inference tier exhausted; completed shards retained"
            )
        resource_path = data.root / "inference-resources.json"
        resource_settings = (
            json.loads(resource_path.read_text()).get(str(caches[0].model), {})
            if resource_path.exists()
            else {}
        )
        if resource_settings:
            import torch

            threads = int(resource_settings.get("threads", 1))
            if not 1 <= threads <= 4:
                raise ValueError("Thread budget outside verified host range")
            enc.backend.threads = threads
            torch.set_num_threads(threads)
        part = [i for group in groups[start : start + 64] for i in group]
        before = time.perf_counter()
        rows = [data.items[i] for i in part]
        values = (
            enc.backend.encode_records(rows, views=views, role=role)
            if native
            else enc.encode_records(rows, role=role)
        )
        elapsed = time.perf_counter() - before
        for v, cache in enumerate(caches):
            positions = [j for j, i in enumerate(part) if i not in cache.completed]
            if positions:
                cache.put(
                    [part[j] for j in positions],
                    values[v, positions],
                    dict(
                        kind="cycle5-local-forward",
                        role=role,
                        shared_views=len(caches),
                        seconds=elapsed,
                        batch_size=batch_size,
                        threads=enc.backend.threads,
                        forward_passes_cumulative=enc.forward_passes,
                        tokens_cumulative=enc.tokens,
                    ),
                )
        print(
            json.dumps(
                dict(
                    model=caches[0].model,
                    modes=[c.mode for c in caches],
                    role=role,
                    rows=len(part),
                    seconds=elapsed,
                    remaining_groups=max(0, len(groups) - start - 64),
                )
            ),
            flush=True,
        )
    return enc.backend


def macro(q, p, rows, inventory, aliases):
    scores = unit(q) @ unit(p).T
    groups = defaultdict(lambda: defaultdict(list))
    concepts = {x["id"] for x in inventory}
    for i, row in enumerate(rows):
        gold = sorted(set(row.get("senses", [row.get("concept")])) & concepts)
        if not gold:
            continue
        candidates = aliases.get(row["expression"].casefold(), [])
        pred = (
            inventory[candidates[int(np.argmax(scores[i, candidates]))]]["id"]
            if candidates
            else None
        )
        groups[row["expression"]][gold[0]].append(float(pred in gold))
    eligible = [senses for senses in groups.values() if len(senses) >= 2]
    return (
        float(
            np.mean(
                [np.mean([np.mean(v) for v in senses.values()]) for senses in eligible]
            )
        )
        if eligible
        else None
    )


def selection(root, old_root, model):
    data = Data(root)
    visibility = json.loads((data.root / f"visibility-{model}.json").read_text())
    modes = [name for name, v in visibility["views"].items() if v.get("eligible")]
    all_modes = list(dict.fromkeys(modes + ["native"]))
    caches = {mode: Cache(data, model, mode, old_root, True) for mode in all_modes}
    old = OldData(old_root)
    for c in caches.values():
        print("Reused", c.mode, c.reuse(old), flush=True)
    dev = sorted(data.split("development"), key=lambda i: digest(data.rows[i]["id"]))[
        :600
    ]
    wanted = sorted(
        {j for i in dev for j in data.aliases.get(data.rows[i]["expression"], [])}
    )
    inv = [data.inventory[j] for j in wanted]
    aliases = defaultdict(list)
    for i, p in enumerate(inv):
        for alias in p["aliases"]:
            aliases[alias.casefold()].append(i)
    concepts = {p["id"] for p in inv}
    pool25 = [
        int(i) for i in data.order(0)[:25000] if data.rows[i]["concept"] in concepts
    ]
    backend = None
    native = [c for c in caches.values() if c.mode.startswith("native")]
    readouts = [[c] for c in caches.values() if not c.mode.startswith("native")]
    for group in ([native] if native else []) + readouts:
        backend = extract(
            data, group, dev + pool25, "query", deadline(root, model), old_root, backend
        )
        backend = extract(
            data,
            group,
            [len(data.rows) + j for j in wanted],
            "document",
            deadline(root, model),
            old_root,
            backend,
        )
    result = dict(
        model=model,
        development_ids=[data.rows[i]["id"] for i in dev],
        development_hash=digest([data.rows[i]["id"] for i in dev]),
        candidate_inventory_ids=[p["id"] for p in inv],
        sizes={},
        final_labels_opened=False,
        eligibility_hash=digest(visibility),
    )
    lookup = {p["id"]: i for i, p in enumerate(inv)}
    for n in (5000, 25000):
        train = [
            int(i) for i in data.order(0)[:n] if data.rows[i]["concept"] in concepts
        ]
        ranked = []
        values = {}
        for mode, cache in caches.items():
            q = cache.get(dev)
            p = cache.get([len(data.rows) + j for j in wanted])
            x = cache.get(train)
            sums = np.zeros_like(p)
            counts = np.zeros(len(p))
            for vector, i in zip(x, train):
                j = lookup[data.rows[i]["concept"]]
                sums[j] += vector
                counts[j] += 1
            proto = p.copy()
            found = counts > 0
            proto[found] = sums[found] / counts[found, None]
            dscore = macro(q, p, [data.rows[i] for i in dev], inv, aliases)
            escore = macro(q, proto, [data.rows[i] for i in dev], inv, aliases)
            values[mode] = dict(
                definitions=dscore,
                training_centroid=escore,
                objective=(dscore + escore) / 2,
                eligible=mode in modes,
                prototypes_with_training_support=int(found.sum()),
                label_observations=len(train),
            )
            if mode in modes:
                ranked.append(
                    (
                        -(dscore + escore) / 2,
                        not mode.startswith("native"),
                        all_modes.index(mode),
                        mode,
                    )
                )
        selected = min(ranked)[-1] if ranked else None
        result["sizes"][str(n)] = dict(views=values, selected=selected)
    result["selected"] = result["sizes"]["25000"]["selected"]
    result["selection_training_size"] = 25000
    if result["selected"]:
        result["identity"] = caches[result["selected"]].identity
    save(data.root / f"selection-{model}.json", result)
    print("SELECTED", model, result["selected"], flush=True)


def full(root, old_root, model):
    data = Data(root)
    selection = json.loads((data.root / f"selection-{model}.json").read_text())
    mode = selection["selected"]
    if mode is None:
        return
    selected = Cache(data, model, mode, old_root, True)
    baseline = (
        selected if mode == "native" else Cache(data, model, "native", old_root, True)
    )
    old = OldData(old_root)
    for cache in {selected, baseline}:
        cache.reuse(old)
    backend = None
    for cache in list(dict.fromkeys([selected, baseline])):
        backend = extract(
            data,
            [cache],
            list(range(len(data.rows), len(data.items))),
            "document",
            deadline(root, model),
            old_root,
            backend,
        )
        backend = extract(
            data,
            [cache],
            data.split("calibration")
            + data.split("development")
            + data.split("evaluation"),
            "query",
            deadline(root, model),
            old_root,
            backend,
        )
    # Finish the locked 50k/seed-0 comparison before spending the remaining tier
    # on cross-seed scaling. Every exact nested sample stays unchanged.
    schedule = [
        (1000, 0),
        (5000, 0),
        (10000, 0),
        (25000, 0),
        (50000, 0),
        (1000, None),
        (5000, None),
        (10000, None),
        (25000, None),
        (50000, None),
    ]
    for n, priority_seed in schedule:
        seeds = list(range(3)) if priority_seed is None else [priority_seed]
        ids = sorted({int(i) for seed in seeds for i in data.order(seed)[:n]})
        backend = extract(
            data, [selected], ids, "query", deadline(root, model), old_root, backend
        )
        save(
            data.root
            / f"{'full' if priority_seed is None else 'seed0'}-{model}-n{n}.json",
            dict(
                model=model,
                mode=mode,
                n=n,
                seeds=seeds,
                union_observations=len(ids),
                identity=selected.identity,
                training_hashes={
                    str(seed): digest(
                        [data.rows[i]["id"] for i in data.order(seed)[:n]]
                    )
                    for seed in seeds
                },
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    p.add_argument("--phase", choices=["selection", "full", "both"], default="both")
    a = p.parse_args()
    if a.phase in {"selection", "both"}:
        selection(a.root, a.old_root, a.model)
    if a.phase in {"full", "both"}:
        full(a.root, a.old_root, a.model)
