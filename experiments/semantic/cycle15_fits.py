"""Matched compressed/full-width ridge fits from immutable C14 token vectors."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from perception.contracts import digest
from perception.registration_lattice import RegistrationLattice
from perception.role_decisions import candidates, features, RoleReadout
from .cycle15_common import OLD, PUBLIC, cohort, message
from .cycle4_corpus import save
from .cycle8_corpus import sha


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    rows = []
    labels = []
    groups = []
    contracts = []
    data = cohort("train")
    for i, row in enumerate(data):
        doc, registered, _, _ = ex.extract(message(row))
        pairs = []
        target = []
        for event in row["labels"]["events"]:
            span = doc.char_span(*event["trigger"], alignment_mode="strict")
            if span is None or len(span) != 1:
                continue
            gold = {tuple(a["head"]): set() for a in event["arguments"]}
            for a in event["arguments"]:
                gold[tuple(a["head"])].add(a["role"])
            for h in candidates(doc, registered, span.root.i, "registered"):
                pairs.append((span.root.i, h))
                target.append(
                    sorted(gold.get((doc[h].idx, doc[h].idx + len(doc[h].text)), set()))
                )
        cache = OLD / "role-train-encoding" / f"{i}.npz"
        header = json.loads(cache.with_suffix(".json").read_text())
        assert header["id"] == row["id"] and sha(cache) == header["array_sha256"]
        rows.append((row, doc, pairs, cache))
        labels.extend(target)
        groups.extend([row["source"]] * len(pairs))
        contracts.append(
            dict(
                id=row["id"],
                source=row["source"],
                pairs=pairs,
                labels=target,
                token_sha256=sha(cache),
            )
        )
    n = len(labels)
    forecast = dict(
        rows=n,
        widths=[188, 4156],
        matrix_bytes=n * (188 + 4156) * 8,
        peak_rss_forecast_bytes=n * 4157 * 8 * 5 + 4157**2 * 8 * 4 + 1024**3,
        feature_parameters={
            "compressed": 189 * (len({x for ls in labels for x in ls}) + 1),
            "full": 4157 * (len({x for ls in labels for x in ls}) + 1),
        },
        solve="float64 positive-ridge primal LAPACK solve; train-only mean/std floor .05; same attachment weighting and positive-role targets",
        expected_fit_seconds_upper=900,
        forwards=0,
        source_hash=digest([r["source"] for r in data]),
        row_hash=digest(contracts),
        label_hash=digest(labels),
        stability_seeds="0 primary; optional 1/2 not admitted to preserve runtime/verification reserve",
    )
    save(output / "forecast.json", forecast)
    save(PUBLIC / "cycle-15-width-forecast.json", forecast)
    import os

    st = os.statvfs(output)
    if (
        forecast["peak_rss_forecast_bytes"] > 12 * 1024**3
        or st.f_bavail * st.f_frsize - forecast["matrix_bytes"] < 20 * 1024**3
    ):
        raise MemoryError(
            "RESOURCE_BLOCKED matched width matrices; no silent feature/cohort reduction"
        )
    matrices = {
        width: np.lib.format.open_memmap(
            output / (width + ".npy"), mode="w+", dtype=np.float64, shape=(n, size)
        )
        for width, size in [("compressed", 188), ("full", 4156)]
    }
    offset = 0
    started = time.monotonic()
    for i, (row, doc, pairs, cache) in enumerate(rows):
        with np.load(cache) as z:
            vectors = z["tokens"]
        for width, array in matrices.items():
            array[offset : offset + len(pairs)] = features(doc, pairs, vectors, width)
        offset += len(pairs)
        if i % 32 == 0:
            print(json.dumps(dict(documents=i + 1, rows=offset)), flush=True)
    for array in matrices.values():
        array.flush()
    save(
        output / "labels.json", dict(labels=labels, groups=groups, contracts=contracts)
    )
    save(
        output / "receipt.json",
        dict(
            forecast,
            feature_seconds=time.monotonic() - started,
            arrays={w: sha(output / (w + ".npy")) for w in matrices},
            labels_sha256=sha(output / "labels.json"),
        ),
    )


def train(cache, output):
    cache, output = Path(cache), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    labels = json.loads((cache / "labels.json").read_text())
    fits = {}
    for width in ["compressed", "full"]:
        x = np.load(cache / (width + ".npy"), mmap_mode="r")
        for regularization in [1, 10, 100]:
            began = time.monotonic()
            model = RoleReadout.fit(
                x, labels["labels"], labels["groups"], True, regularization, 0
            )
            name = f"{width}-{regularization}-0"
            path = output / (name + ".npz")
            model.save(path)
            fits[name] = dict(
                path=str(path),
                sha256=sha(path),
                contract=model.contract,
                width=width,
                dimensions=len(model.mean),
                parameters=model.weight.size + model.attach_weight.size,
                classes=model.classes,
                seconds=time.monotonic() - began,
                regularization=regularization,
                seed=0,
            )
            save(
                output / "fits.json",
                dict(
                    fits=fits,
                    cache_receipt_sha256=sha(cache / "receipt.json"),
                    training_rows=len(x),
                    forwards=0,
                ),
            )
            print(json.dumps(fits[name]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    train(a.cache, a.output) if a.cache else prepare(a.output)
