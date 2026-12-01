"""Development-only extension after failed original BGE visibility views."""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle5_visibility import assess, fixtures, make_encoder


def run(root, old_root, model):
    root = Path(root)
    tier = json.loads((root / "primary-tier.json").read_text())
    deadline = datetime.fromisoformat(tier["deadline"]).timestamp()
    if model != 1 or time.time() >= deadline:
        raise ValueError("Only preregistered BGE extension within primary tier")
    rows, definitions = fixtures()
    views = [
        (layer, pool) for layer in (6, 12, 18, 24) for pool in ("mean", "first", "last")
    ]
    encoder = make_encoder(old_root, model, "native", batch_size=24)
    encoder.backend.inference_deadline = deadline
    started = time.perf_counter()
    queries = encoder.backend.encode_records(rows, views=views)
    if time.time() >= deadline:
        raise TimeoutError("Primary tier deadline before definitions")
    prototypes = encoder.backend.encode_records(
        definitions, views=views, role="document"
    )
    report = json.loads((root / f"visibility-{model}.json").read_text())
    for i, (layer, pool) in enumerate(views):
        mode = f"native-layer{layer}-{pool}"
        view = make_encoder(old_root, model, mode, backend=encoder.backend)
        assessment = assess(rows, queries[i], prototypes[i], view.access.suffix_access)
        report["views"][mode] = dict(
            status="COMPLETED",
            **assessment,
            space=asdict(view.space),
            contract=asdict(view.contract),
            access=asdict(view.access),
            capabilities=view.capabilities(),
            shared_sweep_seconds=time.perf_counter() - started,
            adaptive_development_extension=True,
        )
        np.savez(
            root / f"visibility-{model}-{mode}.npz",
            queries=queries[i],
            definitions=prototypes[i],
        )
        print(mode, assessment["eligible"], assessment["metrics"]["switch"], flush=True)
    save(root / f"visibility-{model}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-5")
    parser.add_argument("--old-root", default=".semantic/cycle-4")
    parser.add_argument("--model", type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.old_root, args.model)
