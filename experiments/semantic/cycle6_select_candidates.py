"""Development-only template choice; never opens sealed final labels."""

import json
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_metrics import labeled
from .cycle6_extract import Data, PairCache


def select(root):
    root = Path(root)
    data = Data(root)
    ids = [i for i, r in enumerate(data.rows) if r["split"] == "development"]
    rows = labeled([data.rows[i] for i in ids], data.inventory)
    known = np.array([bool(r["targets"]) for r in rows])
    weights, groups = balanced_weights(rows, known)
    report = dict(split="development", input_hash=data.input_hash, models={})
    for model in (0, 1):
        attempts = {}
        for template in ("json", "meaning"):
            cache = PairCache(data, model, template)
            correct = []
            for i, row in zip(ids, rows):
                pairs = data.pair_rows[i]
                if not cache.completed.issuperset(j for j, _ in pairs):
                    raise ValueError("Incomplete development candidate scores")
                ranked = sorted(
                    [
                        (float(cache.values[j, 0]), data.inventory[p]["id"])
                        for j, p in pairs
                        if cache.valid[j]
                    ],
                    key=lambda x: (-x[0], x[1]),
                )
                correct.append(bool(ranked and ranked[0][1] in row["targets"]))
            shards = [
                json.loads(p.read_text()) for p in cache.path.glob("shard-*.json")
            ]
            seconds = sum(
                s["seconds"]
                for s in shards
                if all(
                    data.rows[data.pairs[j][0]]["split"] != "final" for j in s["ids"]
                )
            )
            attempts[template] = dict(
                macro=float(np.asarray(correct) @ weights),
                micro=float(np.asarray(correct)[known].mean()),
                groups=groups,
                scorer_id=cache.identity["scorer_id"],
                measured_selection_seconds=seconds,
            )
        chosen = min(
            attempts,
            key=lambda t: (
                -attempts[t]["macro"],
                attempts[t]["measured_selection_seconds"],
                ("json", "meaning").index(t),
            ),
        )
        report["models"][str(model)] = dict(template=chosen, attempts=attempts)
    path = root / "candidate-selection.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("Immutable candidate template selection differs")
    save(path, report)
    save("docs/semantic-perception/cycle-6-candidate-selection.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    select(".semantic/cycle-6")
