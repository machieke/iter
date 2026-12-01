"""Measured CPU thread allocation on fixed training inputs, with vector parity."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Data, deadline
from .cycle5_visibility import make_encoder


def run(root, model):
    root = Path(root)
    data = Data(root)
    selection = json.loads((root / f"selection-{model}.json").read_text())
    ids = data.order(0)[:5000:313].tolist()
    rows = [data.rows[i] for i in ids]
    encoder = make_encoder(
        ".semantic/cycle-4", model, selection["selected"], threads=1, batch_size=16
    )
    encoder.backend.inference_deadline = deadline(root, model)
    reference = encoder.encode_records(rows)[0]
    results = {str(n): dict(times=[], maximum_absolute_error=0.0) for n in (1, 2, 3, 4)}
    for threads in (3, 1, 4, 2, 2, 4, 1, 3):
        torch.set_num_threads(threads)
        started = time.perf_counter()
        vectors = encoder.encode_records(rows)[0]
        item = results[str(threads)]
        item["times"].append(time.perf_counter() - started)
        item["maximum_absolute_error"] = max(
            item["maximum_absolute_error"], float(np.max(abs(vectors - reference)))
        )
    for item in results.values():
        item["median_seconds"] = float(np.median(item["times"]))
        item["eligible"] = item["maximum_absolute_error"] <= 1e-4
    best = min(
        (n for n in results if results[n]["eligible"]),
        key=lambda n: results[n]["median_seconds"],
    )
    save(
        root / "thread-throughput.json",
        dict(
            model=model,
            mode=selection["selected"],
            rows=len(rows),
            training_input_hash=digest([r["id"] for r in rows]),
            thread_order=[3, 1, 4, 2, 2, 4, 1, 3],
            results=results,
            fastest_threads=int(best),
            scope="Primary extraction paused during probe; OS file cache warm; training inputs only; no threshold or representation change",
            tolerance=1e-4,
        ),
    )
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--model", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.model)
