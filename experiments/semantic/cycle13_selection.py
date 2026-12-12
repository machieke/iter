"""Equal-supervision selection grid on native registered occurrences."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from perception.atomspace import AtomSpace, identity, variable as V
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import RegistrationLattice, ENTITY
from perception.scheduling import Budget
from perception.semantic_selection import (
    MentionRanker,
    features,
    syntax_scores,
    typed_graph,
    optimize,
)
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle12_registration import metrics, spans, gold_spans
from .cycle13_common import cohort, message


def cache_vectors(cache, index, row):
    p = Path(cache)
    h = json.loads((p / f"{index}.json").read_text())
    assert h["id"] == row["id"]
    if h["failure"]:
        raise ValueError(h["failure"])
    assert sha(p / f"{index}.npz") == h["array_sha256"]
    a = np.load(p / f"{index}.npz", allow_pickle=False)["bge"]
    return {r["id"]: v for r, v in zip(h["rows"], a)}


def train(cache, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    xx, yy, groups = [], [], []
    for i, row in enumerate(cohort("train")):
        doc, rows, _, _ = ex.extract(message(row))
        vectors = cache_vectors(cache, i, row)
        x = features(doc, rows, vectors, True)
        gold = gold_spans(row, "component")
        y = [
            float(
                len(r["components"]) == 1
                and tuple(r["components"][0]) in gold
                and bool(set(r["kinds"]) & ENTITY)
            )
            for r in rows
        ]
        xx.append(x)
        yy.extend(y)
        groups.extend([row["source"]] * len(rows))
        if i % 32 == 0:
            print(json.dumps(dict(prepared=i + 1)), flush=True)
    x, y = np.concatenate(xx), np.asarray(yy)
    np.savez_compressed(output / "training.npz", x=x, y=y, groups=np.asarray(groups))
    fits = {}
    for context in [False, True]:
        z = x.copy()
        if not context:
            z[:, -17:] = 0
        for seed in range(3):
            name = f"{'context' if context else 'syntax'}-{seed}"
            model = MentionRanker.fit(z, y, groups, context, seed)
            path = output / f"{name}.npz"
            model.save(path)
            fits[name] = dict(
                path=str(path),
                sha256=sha(path),
                contract=model.contract,
                seed=seed,
                contextual=context,
            )
    save(
        output / "fits.json",
        dict(
            fits=fits,
            sources=len(set(groups)),
            examples=len(x),
            positives=int(y.sum()),
            supervision="Annotated mention match, unannotated spans are not certified semantic negatives",
        ),
    )


def relaxed(predicted, gold):
    pairs = sorted(
        [
            (
                max(0, min(b, d) - max(a, c)) / max(1, max(b, d) - min(a, c)),
                (a, b),
                (c, d),
            )
            for a, b in predicted
            for c, d in gold
        ],
        reverse=True,
    )
    usedp, usedg = set(), set()
    for score, p, g in pairs:
        if score >= 0.5 and p not in usedp and g not in usedg:
            usedp.add(p)
            usedg.add(g)
    tp = len(usedp)
    p = tp / max(1, len(predicted))
    r = tp / max(1, len(gold))
    return dict(
        tp=tp,
        predicted=len(predicted),
        gold=len(gold),
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0,
    )


def evaluate(split, cache, fits, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    models = {
        n: MentionRanker.load(f["path"])
        for n, f in json.loads((Path(fits) / "fits.json").read_text())["fits"].items()
    }
    cells = [
        dict(model="heuristic", method="syntax", budget=k, factor=0)
        for k in [32, 64, 128]
    ]
    cells += [
        dict(model=n, method=m, budget=k, factor=f)
        for n in models
        for m in ["independent", "greedy", "beam", "joint"]
        for k in [32, 64, 128]
        for f in ([0] if m == "independent" else [0, 0.25, 1])
    ]
    cells += [dict(model="heuristic", method="none", budget=512, factor=0)]
    if split == "final":
        selected = json.loads(
            Path("docs/semantic-perception/cycle-13-selection.json").read_text()
        )["selector"]
        cells = [cells[-1], selected] if selected != cells[-1] else [selected]
    records = []
    for i, row in enumerate(cohort(split)):
        m = message(row)
        gold = gold_spans(row, "component")
        vectors = cache_vectors(cache, i, row)
        with AtomSpace(output / "stores" / str(i), runtime) as space:
            p = LazyPipeline(space, ex)
            p.register(m, Budget(120, 0))
            rows = p.rows(m.message_id)
            doc = ex.parse(m)
            x = features(doc, rows, vectors, True)
            matrix, edges = typed_graph(doc, rows)
            unary = {"heuristic": syntax_scores(rows, x)}
            for name, model in models.items():
                z = x.copy()
                if not model.contextual:
                    z[:, -17:] = 0
                unary[name] = model.predict(z)
            registered = metrics(spans(rows, "component"), gold)
            for cell in cells:
                arm = "/".join(
                    str(cell[k]) for k in ["model", "method", "budget", "factor"]
                )
                chosen, cost = optimize(
                    unary[cell["model"]],
                    matrix * cell["factor"],
                    cell["budget"],
                    cell["method"],
                )
                ids = [rows[j]["id"] for j in chosen]
                atom = [
                    "Proposal",
                    identity("selection-cell", m.message_id, arm),
                    "SELECTION_COMPARISON",
                    m.message_id,
                    [arm, ids],
                    "NOT_SUPPORT",
                ]
                started = time.perf_counter()
                space.apply(atom[1], [atom])
                actual = space.query(
                    [
                        "Proposal",
                        V("p"),
                        "SELECTION_COMPARISON",
                        m.message_id,
                        [arm, V("ids")],
                        "NOT_SUPPORT",
                    ],
                    V("ids"),
                )[0]
                actual = set(actual)
                selected = [r for r in rows if r["id"] in actual]
                pred = spans(selected, "component")
                records.append(
                    dict(
                        id=row["id"],
                        source=row["source"],
                        arm=arm,
                        cell=cell,
                        registered=registered,
                        selected=metrics(pred, gold),
                        relaxed=relaxed(pred, gold),
                        gold_type_recall={
                            kind: dict(
                                gold=len(
                                    g := {
                                        (mm["start"], mm["end"])
                                        for cluster in row["labels"]["clusters"]
                                        for mm in cluster["mentions"]
                                        if mm["type"] == kind
                                    }
                                ),
                                registered=len(g & spans(rows, "component")),
                                selected=len(g & pred),
                            )
                            for kind in sorted(
                                {
                                    mm["type"]
                                    for cluster in row["labels"]["clusters"]
                                    for mm in cluster["mentions"]
                                }
                            )
                        },
                        false_suppression=len((spans(rows, "component") & gold) - pred),
                        selected_count=len(selected),
                        cost=dict(cost, native_seconds=time.perf_counter() - started),
                        edges=len(edges),
                        nonneutral=sum(e[3] != 0 for e in edges),
                        by_kind={
                            kind: metrics(
                                spans(
                                    [r for r in selected if kind in r["kinds"]],
                                    "component",
                                ),
                                gold,
                            )
                            for kind in sorted({k for r in rows for k in r["kinds"]})
                        },
                    )
                )
        save(output / f"{i}.json", [r for r in records if r["id"] == row["id"]])
        print(json.dumps(dict(completed=i + 1)), flush=True)
    summary = {}
    for arm in sorted({r["arm"] for r in records}):
        group = [r for r in records if r["arm"] == arm]
        summary[arm] = dict(
            cell=group[0]["cell"],
            documents=len(group),
            macro={
                k: float(np.mean([r["selected"][k] for r in group]))
                for k in ["precision", "recall", "f1"]
            },
            registered_recall=float(
                np.mean([r["registered"]["recall"] for r in group])
            ),
            false_suppression=sum(r["false_suppression"] for r in group),
            seconds=sum(
                r["cost"]["seconds"] + r["cost"]["native_seconds"] for r in group
            ),
        )
    eligible = [
        s
        for s in summary.values()
        if s["macro"]["recall"] >= s["registered_recall"] - 0.05
        and s["cell"]["method"] != "none"
    ]
    winner = (
        sorted(
            eligible,
            key=lambda s: (
                -s["macro"]["precision"],
                -s["macro"]["f1"],
                s["cell"]["budget"],
                ["syntax", "independent", "greedy", "beam", "joint"].index(
                    s["cell"]["method"]
                ),
                s["cell"]["model"].startswith("context"),
                s["cell"]["model"],
            ),
        )[0]["cell"]
        if eligible
        else dict(model="heuristic", method="none", budget=512, factor=0)
    )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summary,
            records=records,
            winner=winner,
            eligible=len(eligible),
            argument_coverage_gate="Native registration is unchanged for every selector; UP argument-head registration is checked separately",
            scope="Native registration and batched selection readback; component annotation-relative metrics; not production scheduling latency",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--split", choices=["development", "final"])
    p.add_argument("--cache", required=True)
    p.add_argument("--fits")
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    train(a.cache, a.output) if a.train else evaluate(
        a.split, a.cache, a.fits, a.output, a.runtime
    )
