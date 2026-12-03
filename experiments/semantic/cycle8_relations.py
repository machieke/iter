"""Independent relation diagnostics, open-world factors and actual pinned PLN.

Relation classification is explicitly separate from lexical ConceptID grounding.
Missing independent scope/lexical gold blocks H4 even when these diagnostics run.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, digest
from perception.factor_graph import Factor, FactorGraph, Variable, normalize

from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle6_corpus import sha
from .cycle7_dialogue import grouped_interval
from .cycle7_pln_quality import run_pln
from .cycle7_primary import fit_logistic
from .cycle8_data import read
from .cycle8_observations import inputs
from .cycle8_student import lease


def load(root, final=False):
    root = Path(root)
    summary = read("redocred-summary", root)
    assert sha(root / "redocred-corpus.json") == summary["corpus_sha256"]
    corpus = read("redocred-corpus", root)
    if final:
        from .cycle8_lock import verify_final_locks

        verify_final_locks(root)
        assert sha(root / "redocred-sealed-labels.json") == summary["labels_sha256"]
        labels = read("redocred-sealed-labels", root)
        assert set(labels) == {r["id"] for r in corpus["final"]}
        for r in corpus["final"]:
            r["labels"] = labels[r["id"]]
    return corpus


def labels_for(row, occurrences, pairs, predicates):
    lookup = defaultdict(set)
    for ci, cluster in enumerate(row["labels"]["clusters"]):
        for m in cluster["mentions"]:
            lookup[m["start"], m["end"]].add(ci)
    entity = {o["id"]: lookup[o["start"], o["end"]] for o in occurrences}
    relation = {
        (r["subject"], r["object"], r["predicate"]) for r in row["labels"]["relations"]
    }
    targets = []
    for a, b in pairs:
        gold = [
            i
            for i, p in enumerate(predicates)
            if any((x, y, p) in relation for x in entity[a] for y in entity[b])
        ]
        targets.append(gold or [len(predicates)])
    return targets, entity, relation


def compatibility(corpus, predicates):
    counts = np.zeros((len(predicates), len(predicates)))
    for row in corpus["train"]:
        lookup = defaultdict(set)
        for r in row["labels"]["relations"]:
            if r["predicate"] in predicates:
                lookup[r["subject"], r["object"]].add(predicates.index(r["predicate"]))
        for (a, b), values in lookup.items():
            for x in values:
                for y in lookup.get((b, a), ()):
                    counts[x, y] += 1
    support = np.zeros((len(predicates) + 1, len(predicates) + 1))
    denom = np.maximum(counts.sum(1)[:, None], counts.sum(0)[None, :])
    support[:-1, :-1] = np.where(
        counts >= 5, np.log1p(counts / np.maximum(denom, 1)), 0.0
    )
    return support, counts


def cohort(root, split, final=False):
    root = Path(root)
    corpus = load(root, final)
    texts = {r["id"]: r for r in corpus[split]}
    source, vocab = inputs(root)
    result = []
    for row in source:
        if row["split"] != split:
            continue
        path = root / "relations-constrained" / (digest(row["id"]) + ".json")
        if not path.exists():
            raise FileNotFoundError("Complete finite-classification cohort unavailable")
        observed = json.loads(path.read_text())
        if observed["input_hash"] != digest(row):
            raise ValueError("Relation observation input identity changed")
        targets, entities, relations = labels_for(
            texts[row["id"]], row["occurrences"], row["pairs"], vocab["predicates"]
        )
        logits = np.asarray(
            observed.get(
                "raw_pair_logits",
                np.zeros((len(row["pairs"]), len(vocab["predicates"]) + 1)),
            ),
            float,
        )
        result.append(
            dict(
                id=row["id"],
                pairs=row["pairs"],
                targets=targets,
                logits=logits,
                failed=observed["status"] != "VALID",
                gold_relations=len(relations),
                entities=entities,
            )
        )
    return result


def infer(rows, table, weight, temperature, arm, mode, method):
    output = []
    maximum_error = 0.0
    edges = graphs = iterations = supported_graphs = 0
    started = time.perf_counter()
    if mode == "neutral":
        table = np.zeros_like(table)
    elif mode == "shuffled":
        order = np.random.default_rng(7).permutation(len(table) - 1)
        table = table.copy()
        table[:-1, :-1] = table[:-1, :-1][np.ix_(order, order)]
    classes = table.shape[0]
    for row in rows:
        logits = row["logits"] / temperature
        if arm == "gold":
            logits = np.full_like(logits, -8.0)
            for i, target in enumerate(row["targets"]):
                logits[i, target] = 0.0
        if row["failed"] and arm == "automatic":
            logits = np.full_like(logits, -8.0)
            logits[:, -1] = 0.0
        probabilities = np.array([np.exp(normalize(v)) for v in logits])
        pair_lookup = {tuple(p): i for i, p in enumerate(row["pairs"])}
        visited = set()
        informative = False
        supported = False
        for i, pair in enumerate(row["pairs"]):
            if i in visited:
                continue
            j = pair_lookup.get(tuple(reversed(pair)))
            group = [i] if j is None else [i, j]
            visited.update(group)
            # The same source contributes one joint local factor. Its correlated
            # pair scores form an explicitly tempered composite, not repeated facts.
            local = [normalize(logits[k] / len(group)) for k in group]
            base = [np.exp(v) for v in local]
            if len(group) == 1:
                probabilities[i] = base[0]
                continue
            rule = weight * table
            has_edge = bool(np.any(rule)) and mode != "neutral"
            informative |= has_edge
            supported |= has_edge and any(
                table[a, b] > 0 for a in row["targets"][i] for b in row["targets"][j]
            )
            edges += has_edge
            messages = [rule @ base[1], rule.T @ base[0]]
            if method == "unary":
                updated = base
            elif method in {"pairwise", "pln"}:
                updated = [np.exp(normalize(v + m)) for v, m in zip(local, messages)]
            else:
                candidates = tuple(
                    ["relation:" + str(k) for k in range(classes - 1)] + [UNKNOWN]
                )
                variables = [
                    Variable(str(k), candidates, tuple(np.zeros(classes)))
                    for k in group
                ]
                factors = [
                    Factor(
                        "local",
                        tuple(map(str, group)),
                        local[0][:, None] + local[1][None, :],
                        frozenset({row["id"]}),
                        "joint-correlated-source-composite",
                    )
                ]
                if has_edge:
                    factors.append(
                        Factor(
                            "relation",
                            tuple(map(str, group)),
                            rule,
                            frozenset(
                                {"training-inverse-rule:" + digest(table.tolist())}
                            ),
                            "training-supported-inverse-compatibility",
                        )
                    )
                graph = FactorGraph(variables, factors)
                exact = graph.exact()
                bp = graph.belief_propagation()
                maximum_error = max(
                    maximum_error,
                    max(
                        float(
                            np.max(
                                abs(
                                    exact["marginals"][str(k)] - bp["marginals"][str(k)]
                                )
                            )
                        )
                        for k in group
                    ),
                )
                if not bp["converged"]:
                    raise ValueError("Bounded relation BP did not converge")
                iterations = max(iterations, bp["iterations"])
                updated = [bp["marginals"][str(k)] for k in group]
            for k, value in zip(group, updated):
                probabilities[k] = value
        graphs += informative
        supported_graphs += supported
        for i, (pair, p) in enumerate(zip(row["pairs"], probabilities)):
            output.append(
                dict(
                    id=row["id"] + ":pair:" + str(i),
                    document=row["id"],
                    targets=row["targets"][i],
                    probability=p.tolist(),
                    failed=row["failed"] and arm == "automatic",
                    input_hash=digest(
                        [
                            row["id"],
                            pair,
                            row["logits"][i].tolist(),
                            arm,
                            mode,
                            weight,
                            temperature,
                        ]
                    ),
                )
            )
    return output, dict(
        documents=len(rows),
        informative_graphs=graphs,
        independently_informative_graphs=supported_graphs,
        nonneutral_factor_count=int(edges),
        maximum_exact_bp_marginal_error=maximum_error,
        maximum_bp_iterations=iterations,
        seconds=time.perf_counter() - started,
        connectivity="Disjoint inverse-pair components of size two; exact enumeration has 81 states per component; no forced edges or claim of broad natural graph connectivity",
        scope="Relation-classification variables; not lexical WSD or independent scope grounding",
    )


def actual_pln(root, petta, rows, name):
    cases = []
    for row in rows:
        # Feed the exact bounded relational support into actual PLN. This is a
        # two-rule deduction baseline, not a reimplementation of factor inference.
        support = [(float(v), 1.0) for v in row["probability"]]
        cases.append(
            dict(
                id=row["id"],
                input_hash=digest([row["input_hash"], support]),
                support=support,
            )
        )
    values = []
    receipts = []
    for start in range(0, len(cases), 128):
        lease()
        receipt = run_pln(
            root, petta, cases[start : start + 128], name + "-" + str(start)
        )
        lookup = {tuple(k): v for k, v in zip(receipt["queries"], receipt["truths"])}
        values.extend(
            [lookup[c["id"], j] for j in range(len(c["support"]))]
            for c in cases[start : start + 128]
        )
        receipts.append(
            dict(
                queries=len(receipt["queries"]),
                seconds=receipt["seconds"],
                maximum_truth_drift=receipt["maximum_truth_drift"],
                withdrawals=receipt["withdrawals"],
            )
        )
    return np.asarray(values), receipts


def summary(rows):
    correct = np.array(
        [
            not r["failed"] and int(np.argmax(r["probability"])) in r["targets"]
            for r in rows
        ],
        float,
    )
    known = np.array(
        [any(t < len(r["probability"]) - 1 for t in r["targets"]) for r in rows]
    )
    classes = sorted(
        {t for r in rows for t in r["targets"] if t < len(r["probability"]) - 1}
    )
    per_class = {
        str(c): float(
            np.mean([correct[i] for i, r in enumerate(rows) if c in r["targets"]])
        )
        for c in classes
    }
    nll = [
        -np.log(
            1e-12
            if r["failed"]
            else max(sum(r["probability"][t] for t in r["targets"]), 1e-12)
        )
        for r in rows
    ]
    brier = []
    for r in rows:
        target = np.zeros(len(r["probability"]))
        target[r["targets"]] = 1 / len(r["targets"])
        brier.append(
            2.0
            if r["failed"]
            else float(np.sum((np.array(r["probability"]) - target) ** 2))
        )
    return (
        dict(
            pairs=len(rows),
            known_pairs=int(known.sum()),
            missing_supported_relation=int((~known).sum()),
            accuracy=float(correct.mean()),
            macro=float(np.mean(list(per_class.values()))) if per_class else None,
            per_class=per_class,
            nll=float(np.mean(nll)),
            brier=float(np.mean(brier)),
            failed_inputs=sum(r["failed"] for r in rows),
        ),
        correct,
    )


def macro_interval(a, b, rows, family=4):
    """Resample documents; recompute equally weighted known relation classes."""
    names = sorted({r["document"] for r in rows})
    lookup = {name: i for i, name in enumerate(names)}
    classes = sorted(
        {t for r in rows for t in r["targets"] if t < len(r["probability"]) - 1}
    )
    sums = np.zeros((len(names), len(classes)))
    counts = np.zeros_like(sums)
    for i, r in enumerate(rows):
        for j, target in enumerate(classes):
            if target in r["targets"]:
                sums[lookup[r["document"]], j] += a[i] - b[i]
                counts[lookup[r["document"]], j] += 1
    if not classes:
        return dict(status="INCONCLUSIVE", reason="No known relation classes")
    draws = np.random.default_rng(7).multinomial(
        len(names), np.full(len(names), 1 / len(names)), 2000
    )
    n, s = draws @ counts, draws @ sums
    samples = np.divide(s, n, out=np.zeros_like(s), where=n > 0).sum(1) / np.maximum(
        (n > 0).sum(1), 1
    )
    return dict(
        estimate=float(np.mean(sums.sum(0) / counts.sum(0))),
        nominal=np.quantile(samples, [0.025, 0.975]).tolist(),
        adjusted=np.quantile(samples, [0.025 / family, 1 - 0.025 / family]).tolist(),
        family=family,
        repetitions=2000,
        seed=7,
        documents=len(names),
        known_classes=len(classes),
        known_class_observations=int(counts.sum()),
        adequate=bool(len(names) >= 5 and counts.sum() >= 20),
        scope="Multi-gold class membership; equal weight per observed known relation class, document bootstrap; not lexical WSD macro",
    )


def select(root, petta):
    root = Path(root)
    corpus = load(root)
    predicates = read("relation-vocabulary", root)["predicates"]
    table, counts = compatibility(corpus, predicates)
    cal, dev = cohort(root, "calibration"), cohort(root, "development")
    lock = dict(
        predicates=predicates,
        compatibility=table.tolist(),
        training_counts=counts.tolist(),
        arms={},
        scope_gate="UNAVAILABLE_ANNOTATION",
        minimum_informative_graphs=200,
        source_evidence="One joint local composite factor per inverse-pair component, shared source provenance; independently training-supported positive compatibility, missing rule cells neutral",
        factor_weight_grid=[0, 0.1, 0.3, 1.0],
        temperature_grid=[0.3, 1.0, 3.0, 10.0],
    )
    for arm in ("automatic", "gold"):
        cal_losses = {}
        for temperature in lock["temperature_grid"]:
            values, _ = infer(cal, table, 0.0, temperature, arm, "neutral", "unary")
            cal_losses[str(temperature)] = summary(values)[0]["nll"]
        temperature = float(min(cal_losses, key=lambda k: (cal_losses[k], float(k))))
        scores = {}
        for weight in lock["factor_weight_grid"]:
            values, diagnostic = infer(
                dev, table, weight, temperature, arm, "supported", "factor"
            )
            scores[str(weight)] = dict(
                summary=summary(values)[0], diagnostic=diagnostic
            )
        weight = float(
            min(scores, key=lambda k: (-scores[k]["summary"]["macro"], float(k)))
        )
        conversions = {}
        for mode in ("neutral", "shuffled", "supported"):
            values, _ = infer(cal, table, weight, temperature, arm, mode, "pln")
            truths, receipts = actual_pln(
                root, petta, values, "cal-" + arm + "-" + mode
            )
            target = np.array(
                [
                    j in r["targets"]
                    for r in values
                    for j in range(len(r["probability"]))
                ],
                float,
            )
            fit = fit_logistic(truths.reshape(-1, 2), target)
            conversions[mode] = dict(
                fit=fit,
                receipts=receipts,
                strength_confidence_separate=True,
                normalization="Calibrated per-candidate compatibility divided by candidate sum; not raw PLN truth",
            )
        lock["arms"][arm] = dict(
            temperature=temperature,
            calibration_nll=cal_losses,
            weight=weight,
            development=scores,
            pln_conversion=conversions,
        )
    save(root / "relational-selection.json", lock)
    save("docs/semantic-perception/cycle-8-relational-selection.json", lock)


def extraction(root, final=False):
    root = Path(root)
    corpus = load(root, final)
    source, vocab = inputs(root)
    arms = ("conservative", "parser", "coref", "unconstrained", "constrained", "gold")
    report = dict(
        cells={},
        scope_annotations="UNAVAILABLE",
        coreference_gold="Human revised entity clusters",
        world_assertion_policy="All automatic scope unresolved; no model proposal is asserted world truth",
    )
    for split in (
        ("calibration", "development", "final")
        if final
        else ("calibration", "development")
    ):
        labels = {r["id"]: r for r in corpus[split]}
        for arm in arms:
            counts = defaultdict(int)
            seconds = []
            per_document = []
            for row in [r for r in source if r["split"] == split]:
                gold = labels[row["id"]]["labels"]
                targets, entities, actual = labels_for(
                    labels[row["id"]],
                    row["occurrences"],
                    row["pairs"],
                    vocab["predicates"],
                )
                all_spans = {
                    (m["start"], m["end"])
                    for c in gold["clusters"]
                    for m in c["mentions"]
                }
                observed = {(o["start"], o["end"]) for o in row["occurrences"]}
                counts["documents"] += 1
                counts["gold_occurrences"] += len(all_spans)
                counts["covered_occurrences"] += (
                    len(all_spans & observed) if arm != "gold" else len(all_spans)
                )
                counts["gold_relations_all_predicates"] += len(actual)
                counts["gold_relations_in_vocabulary"] += sum(
                    p in vocab["predicates"] for a, b, p in actual
                )
                if arm == "gold":
                    predicted = set(actual)
                    valid = True
                    counts["valid"] += 1
                    seconds.append(0.0)
                else:
                    path = root / ("relations-" + arm) / (digest(row["id"]) + ".json")
                    if not path.exists():
                        counts["missing_outputs"] += 1
                        per_document.append(
                            dict(
                                id=row["id"],
                                true_positive=0,
                                predicted=0,
                                gold=len(actual),
                                f1=0.0,
                                valid=False,
                            )
                        )
                        continue
                    record = json.loads(path.read_text())
                    valid = record["status"] == "VALID"
                    counts["valid"] += record["status"] == "VALID"
                    counts["invalid_abstain"] += record["status"] != "VALID"
                    counts["decoded_references"] += len(record["relations"]) * 2
                    counts["unindexed_coreference_spans"] += record.get(
                        "unindexed_coreference_spans", 0
                    )
                    error = record.get("error") or ""
                    for category, needle in (
                        (
                            "unsupported_reference_packets",
                            "Unsupported occurrence reference",
                        ),
                        ("unsupported_predicate_packets", "Unsupported predicate"),
                        ("unverified_scope_packets", "Unverified scope"),
                        ("over_budget_packets", "exceeds registered"),
                        ("malformed_json_packets", "JSONDecodeError"),
                    ):
                        counts[category] += needle in error
                    seconds.append(record["seconds"])
                    predicted = set()
                    for r in record["relations"]:
                        if r["predicate"] in {"NONE", "UNRESOLVED", "ABSTAIN"}:
                            continue
                        a, b = entities[r["subject"]], entities[r["object"]]
                        if a and b:
                            predicted.update(
                                (x, y, r["predicate"]) for x in a for y in b
                            )
                        else:
                            predicted.add((r["subject"], r["object"], r["predicate"]))
                    if arm == "coref":
                        for cluster in record["clusters"]:
                            for i, a in enumerate(cluster):
                                for b in cluster[i + 1 :]:
                                    counts["coreference_links"] += 1
                                    counts["correct_coreference_links"] += bool(
                                        entities[a] & entities[b]
                                    )
                tp = len(predicted & actual)
                counts["predicted_relations"] += len(predicted)
                counts["true_positive_relations"] += tp
                per_document.append(
                    dict(
                        id=row["id"],
                        true_positive=tp,
                        predicted=len(predicted),
                        gold=len(actual),
                        f1=2 * tp / max(1, len(predicted) + len(actual)),
                        valid=valid,
                    )
                )
            draws = np.random.default_rng(7).multinomial(
                len(per_document),
                np.full(len(per_document), 1 / len(per_document)),
                2000,
            )
            tp_values = np.array([d["true_positive"] for d in per_document])
            denominators = np.array([d["predicted"] + d["gold"] for d in per_document])
            f1_samples = 2 * (draws @ tp_values) / np.maximum(draws @ denominators, 1)
            validity_samples = (
                draws @ np.array([d["valid"] for d in per_document], float)
            ) / len(per_document)
            report["cells"][arm + "/" + split] = dict(
                status=(
                    "COMPLETED" if not counts["missing_outputs"] else "RESOURCE_BLOCKED"
                ),
                counts=dict(counts),
                occurrence_coverage=counts["covered_occurrences"]
                / max(1, counts["gold_occurrences"]),
                schema_validity=counts["valid"] / max(1, counts["documents"]),
                relation_precision=counts["true_positive_relations"]
                / max(1, counts["predicted_relations"]),
                relation_recall=counts["true_positive_relations"]
                / max(1, counts["gold_relations_all_predicates"]),
                relation_f1=2
                * counts["true_positive_relations"]
                / max(
                    1,
                    counts["predicted_relations"]
                    + counts["gold_relations_all_predicates"],
                ),
                document_bootstrap=dict(
                    repetitions=2000,
                    seed=7,
                    family=6,
                    relation_f1_nominal=np.quantile(
                        f1_samples, [0.025, 0.975]
                    ).tolist(),
                    relation_f1_adjusted=np.quantile(
                        f1_samples, [0.025 / 6, 1 - 0.025 / 6]
                    ).tolist(),
                    schema_validity_adjusted=np.quantile(
                        validity_samples, [0.025 / 6, 1 - 0.025 / 6]
                    ).tolist(),
                ),
                semantic_false_positive_fraction=(
                    1
                    - counts["true_positive_relations"] / counts["predicted_relations"]
                    if counts["predicted_relations"]
                    else None
                ),
                reference_hallucination_scope="Unsupported occurrence/predicate packets are rejected whole, with no silent repair; accepted invalid-reference count is zero by validation. Semantic false positives use annotated relation matches and are not a world-truth hallucination oracle.",
                coreference_link_precision=(
                    counts["correct_coreference_links"] / counts["coreference_links"]
                    if counts["coreference_links"]
                    else None
                ),
                seconds=sum(seconds),
                latency_quantiles=(
                    np.quantile(seconds, [0.5, 0.95, 0.99]).tolist()
                    if seconds
                    else None
                ),
                per_document=per_document,
                note="Exact entity span recall and annotated relation matches; absent relation annotation is not proof of false world fact. Coreference arm only emits links, not typed relation predictions.",
            )
    save(root / "extraction-results.json", report)
    if final:
        save("docs/semantic-perception/cycle-8-extraction-results.json", report)


def final(root, petta):
    root = Path(root)
    lock = read("relational-selection", root)
    data = cohort(root, "final", True)
    table = np.array(lock["compatibility"])
    report = dict(
        cells={},
        comparisons={},
        h4_gate="UNAVAILABLE_ANNOTATION",
        reason="Independent lexical/scope gold absent; natural relation-classification diagnostic is not lexical grounding",
        minimum_informative_graphs=200,
    )
    outcomes = {}
    for arm, config in lock["arms"].items():
        for mode in ("neutral", "shuffled", "supported"):
            for method in ("unary", "pairwise", "factor", "pln"):
                name = arm + "/" + method + "/" + mode
                values, diagnostic = infer(
                    data,
                    table,
                    config["weight"],
                    config["temperature"],
                    arm,
                    mode,
                    method,
                )
                if method == "pln":
                    truths, receipts = actual_pln(
                        root, petta, values, "final-" + arm + "-" + mode
                    )
                    probability = predict(
                        config["pln_conversion"][mode]["fit"], truths.reshape(-1, 2)
                    ).reshape(truths.shape[:2])
                    probability /= probability.sum(1, keepdims=True)
                    for r, p in zip(values, probability):
                        r["probability"] = p.tolist()
                    diagnostic["pln_receipts"] = receipts
                    diagnostic["strength_range"] = [
                        float(truths[:, :, 0].min()),
                        float(truths[:, :, 0].max()),
                    ]
                    diagnostic["confidence_range"] = [
                        float(truths[:, :, 1].min()),
                        float(truths[:, :, 1].max()),
                    ]
                metrics, correct = summary(values)
                outcomes[name] = (values, correct)
                report["cells"][name] = dict(
                    status="COMPLETED",
                    metrics=metrics,
                    diagnostic=diagnostic,
                    propagation_admission=(
                        "ADMITTED_DIAGNOSTIC"
                        if diagnostic["independently_informative_graphs"] >= 200
                        else "UNAVAILABLE_INFORMATIVE_COHORT"
                    ),
                )
                save(root / "relational-results.json", report)
                print(
                    json.dumps(
                        dict(
                            cell=name,
                            metrics=metrics,
                            informative=diagnostic["informative_graphs"],
                        )
                    ),
                    flush=True,
                )
        base = outcomes[arm + "/unary/neutral"]
        for method in ("pairwise", "factor", "pln"):
            rows, correct = outcomes[arm + "/" + method + "/supported"]
            comparison = grouped_interval(
                correct, base[1], [r["document"] for r in rows], family=4
            )
            report["comparisons"][arm + "/" + method] = dict(
                accuracy_difference=comparison,
                known_relation_macro_difference=macro_interval(correct, base[1], rows),
                scope="Document-grouped pair accuracy diagnostic; full natural lexical/scope macro gate unavailable",
            )
        fg = outcomes[arm + "/factor/supported"]
        pln = outcomes[arm + "/pln/supported"]
        report["comparisons"][arm + "/pln-versus-factor"] = dict(
            accuracy_difference=grouped_interval(
                pln[1], fg[1], [r["document"] for r in fg[0]], family=4
            ),
            known_relation_macro_difference=macro_interval(pln[1], fg[1], fg[0]),
        )
    save(root / "relational-results.json", report)
    save("docs/semantic-perception/cycle-8-graph-pln-results.json", report)
    extraction(root, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final", "extraction"])
    p.add_argument(
        "--final",
        action="store_true",
        help="Include locked final annotations when resuming extraction reporting only",
    )
    p.add_argument("--root", default=".semantic/cycle-8")
    p.add_argument("--petta", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    if a.stage == "extraction":
        extraction(a.root, a.final)
    else:
        {"selection": select, "final": final}[a.stage](a.root, a.petta)
