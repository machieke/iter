"""Natural binding factor graphs with neutral missing evidence and calibrated unaries."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, digest
from perception.factor_graph import Factor, FactorGraph, Variable

from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle7_dialogue import Linker, grouped_interval, load
from .cycle7_pln_quality import cases, correct_binding
from .cycle7_primary import logits


def unary(case, fit):
    matrix = np.asarray([[s[0]] for s in case["support"]], float).reshape(-1, 1)
    if not len(matrix):
        return np.ones(1)
    value = logits(fit["candidate_fit"], matrix)
    order = np.sort(value)[::-1]
    u = float(
        predict(
            fit["unknown_fit"],
            [
                [
                    order[0],
                    order[0] - order[1] if len(order) > 1 else 0,
                    np.log1p(len(order)),
                ]
            ],
        )[0]
    )
    p = np.exp(value - value.max())
    p = p / p.sum() * (1 - u)
    return np.append(p, u)


def infer(population, fit, weight, method, oracle_limit=8):
    started = time.monotonic()
    by_dialogue = defaultdict(list)
    for i, c in enumerate(population):
        by_dialogue[c["dialogue"]].append(i)
    predicted = np.full(len(population), -1, int)
    confidence = np.ones(len(population))
    probabilities = {}
    diagnostics = []
    for ids in by_dialogue.values():
        for start in range(0, len(ids), 6):
            chunk = ids[start : start + 6]
            variables = []
            for i in chunk:
                c = population[i]
                names = tuple(
                    "binding:" + digest([v["slot"], v["value"]])
                    for v in c["candidates"]
                ) + (UNKNOWN,)
                # Alternatives can canonicalize to the same binding: distinct
                # candidate identity is required, never silently merge scores.
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate natural binding candidate")
                p = unary(c, fit)
                variables.append(
                    Variable(
                        str(i),
                        names,
                        tuple(np.log(np.maximum(p, 1e-300))),
                        frozenset({c["id"]}),
                    )
                )
            factors = []
            for left, right in zip(variables, variables[1:]):
                table = np.zeros((len(left.candidates), len(right.candidates)))
                for a, ca in enumerate(left.candidates):
                    for b, cb in enumerate(right.candidates):
                        if ca == cb and ca != UNKNOWN:
                            table[a, b] = weight
                if np.any(table):
                    # This is a fitted compatibility prior, not an independent
                    # observation or a recycled unary evidence packet.
                    factors.append(
                        Factor(
                            left.identifier + ":" + right.identifier,
                            (left.identifier, right.identifier),
                            table,
                            frozenset(),
                            "persistent-binding-prior",
                        )
                    )
            graph = FactorGraph(variables, factors)
            if method == "unary":
                marginals = {v.identifier: np.exp(v.log_unary) for v in variables}
                result = dict(
                    marginals=marginals, converged=True, residual=0.0, iterations=0
                )
            elif method == "pairwise":
                scores = {v.identifier: np.array(v.log_unary) for v in variables}
                priors = {v.identifier: np.exp(v.log_unary) for v in variables}
                for f in factors:
                    a, b = f.scope
                    scores[a] += f.log_potential @ priors[b]
                    scores[b] += priors[a] @ f.log_potential
                marginals = {
                    v: np.exp(x - x.max()) / np.exp(x - x.max()).sum()
                    for v, x in scores.items()
                }
                result = dict(
                    marginals=marginals, converged=True, residual=0.0, iterations=1
                )
            else:
                result = graph.belief_propagation(
                    damping=0.5, tolerance=1e-10, maximum_iterations=200
                )
            error = None
            if method == "factor" and len(diagnostics) < oracle_limit:
                exact = graph.exact(maximum_states=4**6)
                error = max(
                    float(
                        np.max(
                            abs(
                                exact["marginals"][v.identifier]
                                - result["marginals"][v.identifier]
                            )
                        )
                    )
                    for v in variables
                )
            diagnostics.append(
                dict(
                    nodes=len(variables),
                    candidates=sum(len(v.candidates) for v in variables),
                    edges=len(factors),
                    density=len(factors)
                    / max(1, len(variables) * (len(variables) - 1) / 2),
                    iterations=result["iterations"],
                    converged=result["converged"],
                    residual=result["residual"],
                    exact_error=error,
                )
            )
            for i in chunk:
                p = result["marginals"][str(i)]
                winner = int(p.argmax())
                predicted[i] = (
                    winner if winner < len(population[i]["candidates"]) else -1
                )
                confidence[i] = float(p.max())
                probabilities[str(i)] = p
    correct = np.array([correct_binding(p, c) for p, c in zip(predicted, population)])
    known = np.array([c["known"] for c in population])
    groups = defaultdict(list)
    for i, c in enumerate(population):
        if c["known"]:
            label = tuple(
                sorted(
                    c["candidates"][j]["slot"] + ":" + c["candidates"][j]["value"]
                    for j in c["targets"]
                )
            ) or ("known-retrieval-miss",)
            groups[label].append(bool(correct[i]))
    return dict(
        correct=correct,
        predicted=predicted,
        confidence=confidence,
        known=known,
        summary=dict(
            cases=len(population),
            known_cases=int(known.sum()),
            accuracy=float(correct.mean()),
            known_accuracy=float(correct[known].mean()) if known.any() else None,
            macro_known_retrieved_binding=(
                float(np.mean([np.mean(v) for v in groups.values()]))
                if groups
                else None
            ),
            macro_limitation="Retrieved binding classes; known retrieval misses are a separate failure stratum, not lexical senses",
            missing_candidates=sum(not c["candidates"] for c in population),
            graphs=len(diagnostics),
            nonconverged=sum(not d["converged"] for d in diagnostics),
            maximum_residual=max((d["residual"] for d in diagnostics), default=0),
            maximum_exact_error=max(
                (d["exact_error"] for d in diagnostics if d["exact_error"] is not None),
                default=None,
            ),
            seconds=time.monotonic() - started,
            graph_diagnostics=diagnostics,
        ),
    )


def run(root, stage):
    root = Path(root)
    corpus, schemas = load(root, stage == "final")
    linker = Linker(corpus, schemas)
    calibration = json.loads((root / "pln-quality-selection.json").read_text())
    lock_path = root / "relational-selection.json"
    lock = (
        json.loads(lock_path.read_text())
        if stage == "final"
        else dict(
            arms={},
            weights=[0, 0.25, 0.5, 1, 2],
            maximum_graph_nodes=6,
            fit_scope="Unary calibration on calibration; compatibility weight on development; no independent lexical relation gold",
            pln_revision=calibration["runtime_revision"],
        )
    )
    output = dict(
        arms={},
        comparisons={},
        lexical_gate="BLOCKED: independent natural lexical relation annotations unavailable",
        scope="Natural task binding diagnostic, not lexical WSD confirmation",
    )
    for arm in ("automatic", "gold"):
        population = cases(
            root, corpus["final" if stage == "final" else "development"], linker, arm
        )
        fit = calibration["arms"][arm]["none"]
        if stage == "selection":
            lock["arms"][arm] = {}
            for method in ("pairwise", "factor"):
                attempts = []
                for weight in lock["weights"]:
                    result = infer(population, fit, weight, method)
                    attempts.append(dict(weight=weight, metrics=result["summary"]))
                best = max(
                    attempts,
                    key=lambda r: (
                        (r["metrics"]["macro_known_retrieved_binding"] or 0),
                        r["metrics"]["accuracy"],
                        -r["weight"],
                    ),
                )
                lock["arms"][arm][method] = dict(
                    weight=best["weight"],
                    attempts=attempts,
                    development_ids_hash=digest([c["id"] for c in population]),
                )
        else:
            results = {
                method: infer(
                    population,
                    fit,
                    0 if method == "unary" else lock["arms"][arm][method]["weight"],
                    method,
                )
                for method in ("unary", "pairwise", "factor")
            }
            output["arms"][arm] = {m: r["summary"] for m, r in results.items()}
            for method in ("pairwise", "factor"):
                result = results[method]
                comparison = grouped_interval(
                    result["correct"],
                    results["unary"]["correct"],
                    [c["dialogue"] for c in population],
                    family=4,
                )
                mask = result["known"]
                comparison["known_binding_only"] = (
                    grouped_interval(
                        result["correct"][mask],
                        results["unary"]["correct"][mask],
                        [c["dialogue"] for c in population if c["known"]],
                        family=4,
                    )
                    if mask.any()
                    else None
                )
                comparison["lexical_quality_gate"] = output["lexical_gate"]
                output["comparisons"][arm + "/" + method] = comparison
    if stage == "selection":
        save(lock_path, lock)
        save("docs/semantic-perception/cycle-7-relational-selection.json", lock)
    else:
        save(root / "relational-results.json", output)
        save("docs/semantic-perception/cycle-7-relational-results.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    run(a.root, a.stage)
