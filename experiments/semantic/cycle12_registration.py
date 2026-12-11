"""Input-only admission sweeps and native registration coverage, with sealed finals."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.atomspace import AtomSpace
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import ENTITY, RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle12_common import cohort, message

POLICIES = ["frozen", "quotas", "union", "high-recall"]
CAPS = [64, 128, 256, 512, 1024]


def gold_spans(row, dataset):
    if dataset == "component":
        return {
            (m["start"], m["end"])
            for c in row["labels"]["clusters"]
            for m in c["mentions"]
        }
    return {tuple(a["head"]) for e in row["labels"]["events"] for a in e["arguments"]}


def metrics(predicted, gold):
    tp = len(predicted & gold)
    p = tp / max(1, len(predicted))
    r = tp / max(1, len(gold))
    return dict(
        tp=tp,
        predicted=len(predicted),
        gold=len(gold),
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
    )


def spans(rows, dataset):
    return {
        tuple(r["components"][0])
        for r in rows
        if len(r["components"]) == 1 and (dataset == "role" or set(r["kinds"]) & ENTITY)
    }


def run(split, output, runtime, native=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = RegistrationLattice()
    records = []
    selection = (
        json.loads(Path("docs/semantic-perception/cycle-12-selection.json").read_text())
        if split == "final"
        else None
    )
    cells = (
        [
            (p, 64 if p == "frozen" else selection["registration"]["cap"])
            for p in POLICIES
        ]
        if selection
        else [(p, c) for p in POLICIES for c in ([64] if p == "frozen" else CAPS)]
    )
    for dataset in ("component", "role"):
        for index, row in enumerate(cohort(split, dataset=dataset)):
            m = message(row)
            gold = gold_spans(row, dataset)
            _, generated, generator = extractor.proposals(m)
            for policy, cap in cells:
                started = time.perf_counter()
                failure = None
                actual = []
                stats = {}
                extractor.registration_selection = policy
                extractor.registration_budget = cap
                _, admitted, _, detail = extractor.extract(m)
                if native:
                    try:
                        store = output / "stores" / f"{dataset}-{index}-{policy}-{cap}"
                        with AtomSpace(store, runtime) as s:
                            p = LazyPipeline(s, extractor)
                            receipt = p.register(m, Budget(120, 0))
                            actual = p.rows(m.message_id)
                            stats = dict(
                                atoms=s.stats(),
                                registration=receipt,
                                journal_bytes=(store / "journal.jsonl").stat().st_size,
                            )
                            assert not s.atoms("Assertion") and not s.atoms("Referent")
                    except Exception as error:
                        failure = type(error).__name__ + ": " + str(error)
                predicted = spans(actual if native else admitted, dataset)
                r = dict(
                    id=row["id"],
                    source=row["source"],
                    dataset=dataset,
                    policy=policy,
                    cap=cap,
                    generator=metrics(spans(generated, dataset), gold),
                    admission=metrics(spans(admitted, dataset), gold),
                    native=metrics(predicted, gold) if native else None,
                    metrics=metrics(predicted, gold),
                    losses=dict(
                        generator=len(gold - spans(generated, dataset)),
                        admission=len(
                            (gold & spans(generated, dataset))
                            - spans(admitted, dataset)
                        ),
                        registration=len((gold & spans(admitted, dataset)) - predicted)
                        if native
                        else None,
                    ),
                    detail=detail,
                    stats=stats,
                    failure=failure,
                    seconds=time.perf_counter() - started,
                )
                records.append(r)
            save(output / f"{dataset}-{index}.json", records[-len(cells) :])
            print(json.dumps(dict(dataset=dataset, completed=index + 1)), flush=True)
    summaries = {}
    for dataset in ("component", "role"):
        for policy, cap in cells:
            rows = [
                r
                for r in records
                if r["dataset"] == dataset and r["policy"] == policy and r["cap"] == cap
            ]
            summaries[f"{dataset}/{policy}/{cap}"] = dict(
                documents=len(rows),
                groups=len({r["source"] for r in rows}),
                failures=sum(r["failure"] is not None for r in rows),
                macro={
                    k: float(np.mean([r["metrics"][k] for r in rows]))
                    for k in ("precision", "recall", "f1")
                },
                totals={
                    k: sum(r["metrics"][k] for r in rows)
                    for k in ("tp", "predicted", "gold")
                },
                seconds=sum(r["seconds"] for r in rows),
            )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summaries,
            records=records,
            native_registration=native,
            scope="Entity mention or argument-head component labels; unannotated spans are not certified false occurrences",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "final"], default="development")
    p.add_argument("--output", required=True)
    p.add_argument("--native", action="store_true")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.split, a.output, a.runtime, a.native)
