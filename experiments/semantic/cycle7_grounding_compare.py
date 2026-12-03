"""Matched task-binding macro comparison of normalized graphs and actual PLN."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cycle4_corpus import save
from .cycle7_dialogue import Linker, grouped_interval, load
from .cycle7_pln_quality import cases, correct_binding, features, predictions, run_pln
from .cycle7_relational import infer


def macro_comparison(a, b, population):
    ids = [i for i, c in enumerate(population) if c["known"] and c["targets"]]
    if not ids:
        return dict(status="COVERAGE_BLOCKED", observations=0)
    labels = [
        tuple(
            sorted(
                (
                    population[i]["candidates"][j]["slot"],
                    population[i]["candidates"][j]["value"],
                )
                for j in population[i]["targets"]
            )
        )
        for i in ids
    ]
    names = sorted({population[i]["dialogue"] for i in ids})
    classes = sorted(set(labels))
    dl = {v: i for i, v in enumerate(names)}
    cl = {v: i for i, v in enumerate(classes)}
    sums = np.zeros((len(names), len(classes)))
    counts = sums.copy()
    for i, label in zip(ids, labels):
        d, c = dl[population[i]["dialogue"]], cl[label]
        sums[d, c] += float(a[i]) - float(b[i])
        counts[d, c] += 1
    estimate = float(np.mean(sums.sum(0) / counts.sum(0)))
    rng = np.random.default_rng(7)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=2000)
    n = draws @ counts
    total = draws @ sums
    average = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
    samples = average.sum(1) / (n > 0).sum(1)
    return dict(
        estimate=estimate,
        adjusted=np.quantile(samples, [0.025 / 4, 1 - 0.025 / 4]).tolist(),
        observations=len(ids),
        dialogues=len(names),
        binding_classes=len(classes),
        known_retrieval_misses=sum(c["known"] and not c["targets"] for c in population),
        adequate=len(ids) >= 20 and len(names) >= 5,
        repetitions=2000,
        seed=7,
        scope="Equal-weight retrieved gold binding classes; known retrieval misses separately counted and retained in all-known micro endpoint",
    )


def run(root, petta):
    root = Path(root)
    corpus, schemas = load(root, True)
    linker = Linker(corpus, schemas)
    cal = json.loads((root / "pln-quality-selection.json").read_text())
    lock = json.loads((root / "relational-selection.json").read_text())
    report = dict(
        arms={},
        lexical_semantic_gate="BLOCKED: independent lexical relation gold unavailable",
        scope="Identical candidates, observations and fixed calibration fits; PLN strength/confidence undergo separate fitted conversion, never equated to normalized posterior",
    )
    for arm in ("automatic", "gold"):
        population = cases(root, corpus["final"], linker, arm)
        raw = run_pln(root, petta, population, "final-" + arm)
        outcomes = {}
        for method in ("none", "relational", "pln"):
            predicted, _, _, _ = predictions(
                population, features(population, raw, method), cal["arms"][arm][method]
            )
            outcomes[method] = np.array(
                [correct_binding(p, c) for p, c in zip(predicted, population)]
            )
        for method in ("pairwise", "factor"):
            outcomes[method] = infer(
                population,
                cal["arms"][arm]["none"],
                lock["arms"][arm][method]["weight"],
                method,
            )["correct"]
        pairs = (
            ("factor", "none"),
            ("factor", "pairwise"),
            ("pln", "relational"),
            ("pln", "factor"),
        )
        report["arms"][arm] = dict(
            cases=len(population),
            known=sum(c["known"] for c in population),
            methods={
                name: dict(
                    accuracy=float(value.mean()),
                    macro_known_retrieved=macro_comparison(
                        value, np.zeros(len(value)), population
                    ),
                )
                for name, value in outcomes.items()
            },
            comparisons={
                a
                + "/"
                + b: dict(
                    macro=macro_comparison(outcomes[a], outcomes[b], population),
                    micro=grouped_interval(
                        outcomes[a],
                        outcomes[b],
                        [c["dialogue"] for c in population],
                        family=4,
                    ),
                )
                for a, b in pairs
            },
        )
    save(root / "grounding-comparison.json", report)
    save("docs/semantic-perception/cycle-7-grounding-comparison.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--petta", required=True)
    a = p.parse_args()
    run(a.root, a.petta)
