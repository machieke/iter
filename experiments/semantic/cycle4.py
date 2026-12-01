"""Development-only representation selection and locked Cycle 4 experiments."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit
from perception.transfer import PairedMoments, fit_moments

from .cycle3_corpus import nested_order
from .cycle4_corpus import load, save
from .cycle4_metrics import summary

PAIRS = list(itertools.permutations(range(3), 2))
SIZES = (1000, 5000, 10000, 25000, 50000)


def vectors(meta, array, view, ids):
    ids = np.asarray(ids, dtype=int)
    if meta.get("compact", False):
        positions = np.searchsorted(meta["ids"], ids)
        if np.any(positions >= len(meta["ids"])) or not np.array_equal(
            np.asarray(meta["ids"])[positions], ids
        ):
            raise ValueError("Observation absent from representation cache")
        ids = positions
    result = np.asarray(array[view, ids])
    if not np.isfinite(result).all():
        raise ValueError("Unextracted or corrupt representation")
    return result


def scores(query, prototypes):
    return unit(query).astype(np.float32) @ unit(prototypes).astype(np.float32).T


def training_prototypes(x, rows, definitions, inventory):
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    sums = np.zeros_like(definitions)
    counts = np.zeros(len(inventory))
    for vector, row in zip(x, rows):
        i = lookup.get(row["concept"])
        if i is not None:
            sums[i] += vector
            counts[i] += 1
    found = counts > 0
    result = definitions.copy()
    result[found] = sums[found] / counts[found, None]
    return result, int(found.sum())


def select(root, models=(0, 1, 2), native_only=False):
    root = Path(root)
    rows, inventory = load(root)
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    order = train[nested_order([rows[i] for i in train], 0)]
    dev = np.array([i for i, r in enumerate(rows) if r["split"] == "development"])
    dev_rows = [rows[i] for i in dev]
    prototype_ids = np.arange(len(rows), len(rows) + len(inventory))
    metadata = {m: json.loads((root / f"pilot-{m}.json").read_text()) for m in models}
    arrays = {m: np.load(metadata[m]["array"], mmap_mode="r") for m in models}
    checkpoint = root / "selection-attempts.json"
    report = (
        json.loads(checkpoint.read_text())
        if checkpoint.exists()
        else dict(native={}, transfer={}, sizes={}, final_labels_opened=False)
    )
    start = time.monotonic()
    for n in (5000, 25000):
        selected_ids = order[:n]
        training_rows = [rows[i] for i in selected_ids]
        top = {}
        for m in models:
            ranked = []
            for view in range(len(metadata[m]["views"]) - 1):
                key = f"{n}:{m}:{view}"
                if key not in report["native"]:
                    x = vectors(metadata[m], arrays[m], view, selected_ids)
                    p = vectors(metadata[m], arrays[m], view, prototype_ids)
                    q = vectors(metadata[m], arrays[m], view, dev)
                    tp, count = training_prototypes(x, training_rows, p, inventory)
                    definitions = summary(scores(q, p), dev_rows, inventory, True)
                    exemplars = summary(scores(q, tp), dev_rows, inventory, True)
                    report["native"][key] = dict(
                        definitions=definitions,
                        training_prototypes=exemplars,
                        training_sense_coverage=count,
                        selection_score=(
                            definitions["sense_balanced_accuracy"]
                            + exemplars["sense_balanced_accuracy"]
                        )
                        / 2,
                    )
                    save(checkpoint, report)
                ranked.append((report["native"][key]["selection_score"], view))
            top[m] = [v for _, v in sorted(ranked, key=lambda x: (-x[0], x[1]))[:2]]
            print("Native shortlist", n, m, top[m], flush=True)
        if native_only:
            continue
        for a, b in itertools.permutations(models, 2):
            for av, bv in itertools.product(top[a], top[b]):
                key = f"{n}:{a}:{b}:{av}:{bv}"
                if key in report["transfer"]:
                    continue
                x = vectors(metadata[a], arrays[a], av, selected_ids)
                y = vectors(metadata[b], arrays[b], bv, selected_ids)
                begin = time.monotonic()
                linear, offset, diagnostics = fit_moments(
                    PairedMoments.from_arrays(x, y), diagnostics=False
                )
                query = vectors(metadata[a], arrays[a], av, dev) @ linear + offset
                prototype = vectors(metadata[b], arrays[b], bv, prototype_ids)
                tp, count = training_prototypes(y, training_rows, prototype, inventory)
                definition = summary(
                    scores(query, prototype), dev_rows, inventory, True
                )
                exemplar = summary(scores(query, tp), dev_rows, inventory, True)
                oracle = vectors(metadata[b], arrays[b], bv, dev)
                report["transfer"][key] = dict(
                    definitions=definition,
                    training_prototypes=exemplar,
                    selection_score=(
                        definition["sense_balanced_accuracy"]
                        + exemplar["sense_balanced_accuracy"]
                    )
                    / 2,
                    geometric_cosine=float(
                        np.mean(np.sum(unit(query) * unit(oracle), axis=1))
                    ),
                    seconds=time.monotonic() - begin,
                )
                save(checkpoint, report)
                print(
                    "Compared",
                    key,
                    report["transfer"][key]["selection_score"],
                    flush=True,
                )
        choices = list(itertools.product(*(top[m] for m in models)))

        def objective(choice, field):
            chosen = dict(zip(models, choice))
            return float(
                np.mean(
                    [
                        report["transfer"][f"{n}:{a}:{b}:{chosen[a]}:{chosen[b]}"][
                            field
                        ]
                        for a, b in itertools.permutations(models, 2)
                    ]
                )
            )

        chosen = max(
            choices,
            key=lambda c: (objective(c, "selection_score"), tuple(-v for v in c)),
        )
        geometry = max(
            choices,
            key=lambda c: (objective(c, "geometric_cosine"), tuple(-v for v in c)),
        )
        report["sizes"][str(n)] = dict(
            top_views={str(k): v for k, v in top.items()},
            selected_indices=dict(zip(map(str, models), chosen)),
            selected_views={
                str(m): metadata[m]["views"][v] for m, v in zip(models, chosen)
            },
            geometric_selected_views={
                str(m): metadata[m]["views"][v] for m, v in zip(models, geometry)
            },
            objective=objective(chosen, "selection_score"),
        )
    if native_only:
        return
    report["selected_views"] = report["sizes"]["25000"]["selected_views"]
    report["selection_method"] = (
        "Exact enumeration over the eight shortlisted common-view assignments, equivalent to checking all coordinate-ascent optima"
    )
    report["seconds"] = time.monotonic() - start
    report["data_hash"] = json.loads((root / "corpus-summary.json").read_text())[
        "rows_hash"
    ]
    report["selection_id"] = "cycle4-selection:" + digest(report)
    save(root / "selection-lock.json", report)
    print(json.dumps(report["selected_views"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select"])
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--native-only", action="store_true")
    args = p.parse_args()
    models = (
        tuple(m for m in range(3) if Path(args.root, f"pilot-{m}.json").exists())
        if args.native_only
        else (0, 1, 2)
    )
    select(args.root, models, args.native_only)
