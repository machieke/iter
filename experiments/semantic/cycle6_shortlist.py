"""Matched native/transferred lexical shortlists and explicit global retrieval coverage."""

import argparse
import json
from pathlib import Path

import numpy as np

from perception.representations import unit

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_extract import Cache
from .cycle6_extract import MODES
from .cycle6_metrics import ratio_interval
from .cycle6_primary import Scores, ratio_gate


def views(scores):
    result = {
        f"native-{m}": (scores.values[f"native-{m}"], scores.valid[f"native-{m}"])
        for m in range(3)
    }
    lock = json.loads((scores.root / "alignment-selection.json").read_text())
    registry = json.loads((scores.root / "alignment-registry.json").read_text())
    cache = {m: Cache(scores.data, m, MODES[m]) for m in range(3)}
    r = np.array([r for r, p in scores.data.pairs])
    p = np.array([p for r, p in scores.data.pairs]) + len(scores.rows)
    for direction, chosen in lock["directions"].items():
        record = registry[chosen["selected"]]
        source, target = record["identity"]["source"], record["identity"]["target"]
        mapping = np.load(record["path"])
        query = unit(
            np.asarray(cache[source].array[: len(scores.rows)], float)
            @ mapping["linear"]
            + mapping["offset"]
        )
        prototype = unit(np.asarray(cache[target].array, float))
        cosine = np.einsum("ij,ij->i", query[r], prototype[p])
        valid = np.array(
            [
                i in cache[source].completed and j in cache[target].completed
                for i, j in zip(r, p)
            ]
        )
        result["transfer-" + direction] = cosine, valid
    return result


def shortlist(scores, raw, valid, ids, k, oracle=False):
    output = []
    for i in ids:
        pairs = [(j, p) for j, p in scores.data.pair_rows[i] if valid[j]]
        pairs.sort(key=lambda jp: (-raw[jp[0]], scores.data.inventory[jp[1]]["id"]))
        if oracle:
            pairs.sort(
                key=lambda jp: scores.data.inventory[jp[1]]["id"]
                not in scores.rows[i]["targets"]
            )
        output.append(pairs[:k])
    return output


def correct(scores, candidates, rows, model=None):
    answer, recall = [], []
    for pairs, row in zip(candidates, rows):
        recall.append(
            any(scores.data.inventory[p]["id"] in row["targets"] for j, p in pairs)
        )
        if model is not None:
            name = f"candidate-{model}"
            pairs = sorted(
                [(j, p) for j, p in pairs if scores.valid[name][j]],
                key=lambda jp: (
                    -scores.values[name][jp[0]],
                    scores.data.inventory[jp[1]]["id"],
                ),
            )
        answer.append(
            bool(pairs and scores.data.inventory[pairs[0][1]]["id"] in row["targets"])
        )
    return np.array(answer), np.array(recall)


def run(root, stage):
    root = Path(root)
    scores = Scores(root, stage == "final")
    ids = scores.ids["final" if stage == "final" else "development"]
    rows = [scores.rows[i] for i in ids]
    known = np.array([bool(r["targets"]) for r in rows])
    weights, groups = balanced_weights(rows, known)
    locked = (
        json.loads((root / "shortlist-selection.json").read_text())
        if stage == "final"
        else None
    )
    report = dict(
        split="final" if stage == "final" else "development",
        known=int(known.sum()),
        macro_groups=groups,
        lexical={},
        global_retrieval={},
        lexical_scope="Dataset target occurrence/expression assists candidate alias inventory; not automatic extraction",
        source_only_scope="Transferred retrieval uses only source query vectors; target dictionaries reused; rerankers are explicit additional model calls",
    )
    for name, (raw, valid) in views(scores).items():
        values = {}
        for k in (2, 5, 10, 20):
            candidates = shortlist(scores, raw, valid, ids, k)
            native, recall = correct(scores, candidates, rows)
            item = dict(
                recall=float(recall[known].mean()),
                native_micro=float(native[known].mean()),
                native_macro=float(native @ weights),
                candidates=int(sum(map(len, candidates))),
                rerank={},
            )
            for model in (0, 1):
                reranked, _ = correct(scores, candidates, rows, model)
                item["rerank"][str(model)] = dict(
                    micro=float(reranked[known].mean()),
                    macro=float(reranked @ weights),
                    model_calls="One additional candidate-scoring backend; costs from measured cached inference",
                )
            values[str(k)] = item
        chosen = (
            locked["lexical"][name]["selected_k"]
            if locked
            else next(
                (k for k in (2, 5, 10, 20) if values[str(k)]["recall"] >= 0.95), 20
            )
        )
        candidates = shortlist(scores, raw, valid, ids, chosen)
        _, recall = correct(scores, candidates, rows)
        if stage == "final":
            interval = ratio_interval(recall & known, known, rows)
            gate = "PASS" if ratio_gate(interval, 0.95, True) else "FAIL"
        else:
            interval, gate = None, None
        oracle = shortlist(scores, raw, valid, ids, chosen, True)
        oracle_result = {}
        for model in (0, 1):
            answer, _ = correct(scores, oracle, rows, model)
            oracle_result[str(model)] = dict(
                micro=float(answer[known].mean()),
                macro=float(answer @ weights),
                gold_access="Acceptable known gold concepts prioritized into the K shortlist",
            )
        report["lexical"][name] = dict(
            selected_k=chosen,
            budgets=values,
            oracle=oracle_result,
            selected_recall_interval=interval,
            selected_recall_gate=gate,
        )
    for model in range(3):
        archive = np.load(root / f"global-top20-{model}.npz")
        if str(archive["input_hash"]) != scores.data.input_hash:
            raise ValueError("Global retrieval input identity mismatch")
        top = archive["top"][ids]
        values = {}
        for k in (2, 5, 10, 20):
            recall = np.array(
                [
                    any(
                        p >= 0 and scores.data.inventory[p]["id"] in row["targets"]
                        for p in candidates[:k]
                    )
                    for candidates, row in zip(top, rows)
                ]
            )
            values[str(k)] = dict(recall=float(recall[known].mean()))
        chosen = (
            locked["global_retrieval"][str(model)]["selected_k"]
            if locked
            else next(
                (k for k in (2, 5, 10, 20) if values[str(k)]["recall"] >= 0.95), 20
            )
        )
        recall = np.array(
            [
                any(
                    p >= 0 and scores.data.inventory[p]["id"] in row["targets"]
                    for p in candidates[:chosen]
                )
                for candidates, row in zip(top, rows)
            ]
        )
        interval = (
            ratio_interval(recall & known, known, rows) if stage == "final" else None
        )
        report["global_retrieval"][str(model)] = dict(
            selected_k=chosen,
            budgets=values,
            selected_recall_interval=interval,
            selected_recall_gate=(
                "PASS"
                if interval and ratio_gate(interval, 0.95, True)
                else "FAIL" if interval else None
            ),
            inventory="All 27,025 scoped FEWS dictionary concepts; no alias gate",
        )
    name = "shortlist-results" if stage == "final" else "shortlist-selection"
    save(root / (name + ".json"), report)
    save(
        "docs/semantic-perception/cycle-6-"
        + ("shortlist-metrics" if stage == "final" else "shortlist-selection")
        + ".json",
        report,
    )
    print(
        json.dumps(
            {
                k: {n: v["selected_k"] for n, v in report[k].items()}
                for k in ("lexical", "global_retrieval")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-6")
    a = p.parse_args()
    run(a.root, a.stage)
