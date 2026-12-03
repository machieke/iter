"""Forecasted fresh native inputs with exact immutable-shard resume and role-safe reuse."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle5_visibility import make_encoder
from .cycle7_extract import MODES
from .cycle7_extract import Data as PreviousData
from .cycle8_data import Data
from .cycle8_resources import check_lease


def run(root, model, phase):
    root = Path(root)
    data = Data(root)
    deadline, lease = check_lease(root)
    cache = Cache(data, model, MODES[model], writable=True)
    previous = PreviousData(".semantic/cycle-7")
    old = Cache(previous, model, MODES[model])
    assert {k: v for k, v in old.identity.items() if k != "input_hash"} == {
        k: v for k, v in cache.identity.items() if k != "input_hash"
    }
    lookup = {
        (r["text"], r["start"], r["end"]): i
        for i, r in enumerate(previous.items)
        if i >= len(previous.rows)
    }
    reuse = [
        (i, lookup[(r["text"], r["start"], r["end"])])
        for i, r in enumerate(data.items)
        if i >= len(data.rows)
        and i not in cache.completed
        and (r["text"], r["start"], r["end"]) in lookup
    ]
    for start in range(0, len(reuse), 64):
        chunk = reuse[start : start + 64]
        cache.put(
            [i for i, j in chunk],
            old.get([j for i, j in chunk]),
            dict(
                kind="exact document-role reuse", source_space=old.identity["space_id"]
            ),
        )
    del old, previous
    if phase == "full":
        admission = json.loads((root / "native-admission.json").read_text())
        if admission["status"] != "ADMITTED":
            raise ValueError("Complete native population not admitted")
    encoder = make_encoder(
        ".semantic/cycle-4",
        model,
        MODES[model],
        threads=3 if model == 0 else 4,
        batch_size=16 if model == 0 else 32,
    )
    encoder.backend.inference_deadline = deadline
    encoder.backend.heartbeat = lease
    encoder.backend.early_exit = model == 1
    failures_path = cache.path / "failed-inputs.json"
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else {}
    timings = []

    def encode(ids, role):
        check_lease(root)
        started = time.perf_counter()
        try:
            values = encoder.encode_records([data.items[i] for i in ids], role=role)[0]
        except ValueError as error:
            if not any(
                w in str(error).lower() for w in ("budget", "exceed", "truncat")
            ):
                raise
            if len(ids) > 1:
                split = len(ids) // 2
                encode(ids[:split], role)
                encode(ids[split:], role)
                return
            failures[str(ids[0])] = str(error)
            save(failures_path, failures)
            return
        seconds = time.perf_counter() - started
        timings.append(
            dict(
                rows=len(ids),
                seconds=seconds,
                role=role,
                input_hash=digest([data.items[i]["id"] for i in ids]),
            )
        )
        cache.put(
            ids,
            values,
            dict(
                kind="cycle8-fresh-forward",
                role=role,
                seconds=seconds,
                threads=encoder.backend.threads,
            ),
        )

    for role, ids in (
        (
            "query",
            [
                i
                for i, r in enumerate(data.rows)
                if phase == "full" or r["split"] != "final"
            ],
        ),
        ("document", list(range(len(data.rows), len(data.items)))),
    ):
        ids = sorted(
            (i for i in ids if i not in cache.completed and str(i) not in failures),
            key=lambda i: (len(data.items[i]["text"]), i),
        )
        if phase == "pilot" and ids:
            ids = [
                ids[i]
                for i in np.unique(
                    np.linspace(0, len(ids) - 1, min(64, len(ids))).astype(int)
                )
            ]
        for start in range(0, len(ids), 64):
            encode(ids[start : start + 64], role)
            print(
                json.dumps(
                    dict(
                        model=model,
                        phase=phase,
                        role=role,
                        completed=len(cache.completed),
                        expected=len(data.items),
                    )
                ),
                flush=True,
            )
    report = dict(
        status="COMPLETED",
        model=model,
        phase=phase,
        identity=cache.identity,
        expected=len(data.items),
        completed=len(cache.completed),
        failures=failures,
        reused_document_records=len(reuse),
        forward_calls=encoder.forward_passes,
        timings=timings,
        elapsed_forward_seconds=sum(t["seconds"] for t in timings),
    )
    save(root / f"native-{model}-{phase}.json", report)


def admit(root):
    root = Path(root)
    path = root / "native-admission.json"
    if path.exists():
        raise ValueError("Immutable native admission already exists")
    deadline, _ = check_lease(root)
    data = Data(root)
    estimates = {}
    for model in range(3):
        p = json.loads((root / f"native-{model}-pilot.json").read_text())
        cache = Cache(data, model, MODES[model])
        estimates[str(model)] = {}
        for role, ids in (
            ("query", range(len(data.rows))),
            ("document", range(len(data.rows), len(data.items))),
        ):
            t = [r for r in p["timings"] if r["role"] == role]
            rate = sum(r["seconds"] for r in t) / max(1, sum(r["rows"] for r in t))
            remaining = sum(i not in cache.completed for i in ids)
            estimates[str(model)][role] = dict(
                seconds_per_row=rate,
                remaining=remaining,
                forecast=1.5 * rate * remaining,
            )
    forecast = sum(v["forecast"] for m in estimates.values() for v in m.values()) + 600
    available = deadline - time.time()
    value = dict(
        status="ADMITTED" if forecast + 3600 < available else "RESOURCE_BLOCKED",
        estimates=estimates,
        forecast_seconds=forecast,
        reserved_other_neural_seconds=3600,
        available_seconds=available,
        exact_input_hash=data.input_hash,
        final_labels_used=False,
    )
    save(path, value)
    save("docs/semantic-perception/cycle-8-native-admission.json", value)
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "full", "admit"])
    p.add_argument("--model", type=int)
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    admit(a.root) if a.stage == "admit" else run(a.root, a.model, a.stage)
