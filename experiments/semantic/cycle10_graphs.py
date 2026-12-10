"""Matched native graph ablations and explicit human-component oracles."""

import argparse
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.atom_lattice import LatticeExtractor
from perception.atom_pipeline import AtomPipeline, seed_atoms, role
from perception.atomspace import AtomSpace, variable as V
from perception.context_relations import PREDICATE_MAPPING
from perception.contextual import ContextPipeline, RankedLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle9_evaluate import (
    score,
    sets,
    prf,
    GoldSpanExtractor,
    oracle,
    query_diagnostic,
)
from .cycle10_common import cohort, message, interval

ARMS = [
    "baseline",
    "baseline96",
    "chunking",
    "recognition",
    "discovery",
    "coreference",
    "feedback",
    "attention-pln",
]


def cluster_scores(space, gold):
    spans, _, _, _ = sets(gold)
    occurrences = {
        a[1]: tuple(a[3][0]) for a in space.atoms("Occurrence") if len(a[3]) == 1
    }
    assigned = {}
    for a in space.atoms("Reference"):
        if a[1] in occurrences and occurrences[a[1]] in spans:
            if a[3] == "GOLD_ORACLE":
                assigned[occurrences[a[1]]] = a[2]
            else:
                assigned.setdefault(occurrences[a[1]], a[2])
    # Missing gold mentions retain singleton predictions in oracle-mention metrics.
    predicted = defaultdict(set)
    for span in spans:
        predicted[assigned.get(span, ("missed", span))].add(span)
    predicted = list(predicted.values())
    truth = [{(m["start"], m["end"]) for m in c["mentions"]} for c in gold["clusters"]]
    bp = br = 0
    for s in spans:
        p = next(c for c in predicted if s in c)
        g = next(c for c in truth if s in c)
        bp += len(p & g) / len(p)
        br += len(p & g) / len(g)
    bp /= max(1, len(spans))
    br /= max(1, len(spans))

    def muc(source, target):
        num = den = 0
        for c in source:
            den += len(c) - 1
            num += len(c) - sum(bool(c & t) for t in target)
        return num / den if den else 0

    mp, mr = muc(predicted, truth), muc(truth, predicted)
    sim = np.array(
        [[2 * len(p & g) / (len(p) + len(g)) for g in truth] for p in predicted]
    )
    if sim.size:
        a, b = linear_sum_assignment(-sim)
        cs = float(sim[a, b].sum())
    else:
        cs = 0

    def pack(p, r):
        return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0)

    return dict(
        b_cubed=pack(bp, br),
        muc=pack(mp, mr),
        ceaf_e=pack(cs / max(1, len(predicted)), cs / max(1, len(truth))),
        scope="Gold mention universe, missing mentions are singletons; pair end-to-end remains separately scored",
    )


def mapped_relations(space, gold):
    _, clusters, _, expected = sets(gold)
    occurrences = {
        a[1]: tuple(a[3][0]) for a in space.atoms("Occurrence") if len(a[3]) == 1
    }
    refs = defaultdict(set)
    for a in space.atoms("Reference"):
        refs[a[2]].update(clusters.get(occurrences.get(a[1]), set()))
    result = set()
    unmapped = defaultdict(int)
    for a in space.atoms("Proposition"):
        expr = a[3]
        mapping = PREDICATE_MAPPING["mappings"].get(expr[1])
        if mapping is None:
            unmapped[expr[1]] += 1
            continue
        if (
            mapping.get("requires_kind")
            and role(expr, "kind") not in mapping["requires_kind"]
        ):
            continue
        for h in refs[role(expr, mapping["subject_role"])]:
            for t in refs[role(expr, mapping["object_role"])]:
                result.add((h, mapping["wikidata"], t))
    return dict(
        metric=prf(result, expected),
        unmapped=dict(unmapped),
        annotated_mapping_coverage=sum(p in {"P127", "P3373"} for _, p, _ in expected),
        precision_interpretation="Annotation-relative; absent labels are unverified, not certified negatives",
    )


def chunks(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = LatticeExtractor()
    records = []
    for row in cohort(split):
        msg = message(row)
        gold = sets(row["labels"])[0]
        base.parse(msg)
        for budget in (32, 64, 96):
            for policy in (
                "syntactic",
                "hierarchical",
                "ranked",
                "redundancy",
                "fixed",
            ):
                ex = RankedLattice(policy, budget)
                ex.nlp = base.nlp
                start = time.perf_counter()
                _, spans, edges, detail = ex.extract(msg)
                selected = {
                    tuple(r["components"][0])
                    for r in spans
                    if set(r["kinds"])
                    & {"ENTITY", "NOUN_PHRASE", "PROPN", "NOUN", "PRON", "WINDOW"}
                }
                records.append(
                    dict(
                        id=row["id"],
                        selection=policy,
                        budget=budget,
                        metric=prf(selected, gold),
                        proposal_count=len(spans),
                        nesting=len(edges),
                        seconds=time.perf_counter() - start,
                        detail=detail,
                    )
                )
    summary = {
        f"{p}-{b}": dict(
            macro_f1=float(
                np.mean(
                    [
                        r["metric"]["f1"]
                        for r in records
                        if r["selection"] == p and r["budget"] == b
                    ]
                )
            ),
            mean_proposals=float(
                np.mean(
                    [
                        r["proposal_count"]
                        for r in records
                        if r["selection"] == p and r["budget"] == b
                    ]
                )
            ),
        )
        for b in (32, 64, 96)
        for p in ("syntactic", "hierarchical", "ranked", "redundancy", "fixed")
    }
    save(output / "results.json", dict(split=split, summary=summary, records=records))
    print(json.dumps(summary))


def run(split, output, runtime, selection):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = LatticeExtractor(max_spans=64)
    original = LatticeExtractor(max_spans=96)
    ranked = RankedLattice(selection, 64)
    records = []
    for index, row in enumerate(cohort(split)):
        msg = message(row)
        gold = row["labels"]
        base.parse(msg)
        original.nlp = base.nlp
        ranked.nlp = base.nlp
        for arm in [*ARMS, "gold-span", "gold-referent", "gold-relation", "gold-atom"]:
            began = time.perf_counter()
            failure = None
            stages = []
            with AtomSpace(
                output / "stores" / (str(index) + "-" + arm), runtime
            ) as space:
                space.apply("seed", seed_atoms())
                ex = (
                    base
                    if arm == "baseline"
                    else original
                    if arm == "baseline96"
                    else ranked
                )
                if arm == "gold-span":
                    ex = GoldSpanExtractor(ranked, gold)
                if arm in {"baseline", "baseline96", "chunking"}:
                    pipeline = AtomPipeline(space, ex, feedback=False)
                else:
                    pipeline = ContextPipeline(
                        space,
                        ex,
                        recognition=True,
                        discovery="alias" if arm == "recognition" else "contextual",
                        coreference=arm not in {"recognition", "discovery"},
                        feedback=True,
                        attention=arm == "attention-pln",
                    )
                try:
                    stages = pipeline.run(
                        msg,
                        Budget(60, 5),
                        0
                        if arm == "gold-atom"
                        else 4
                        if arm == "attention-pln"
                        else 3
                        if arm == "feedback"
                        else 2,
                    )
                    if arm.startswith("gold-"):
                        oracle(space, msg, gold, arm)
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                metrics = score(space, gold, arm if arm.startswith("gold-") else None)
                metrics["clusters"] = cluster_scores(space, gold)
                metrics["mapped_relation"] = mapped_relations(space, gold)
                receipt = dict(
                    id=row["id"],
                    arm=arm,
                    metrics=metrics,
                    failure=failure,
                    seconds=time.perf_counter() - began,
                    stages=stages,
                    query=query_diagnostic(space, gold, msg)
                    if arm == "gold-atom" and not failure
                    else None,
                )
                records.append(receipt)
                save(output / (str(index) + "-" + arm + ".json"), receipt)
        if index % 8 == 0:
            print(json.dumps(dict(completed=index + 1, split=split)), flush=True)
    summary = {}
    for arm in [*ARMS, "gold-span", "gold-referent", "gold-relation", "gold-atom"]:
        selected = [r for r in records if r["arm"] == arm]
        values = {}
        for key in ("span", "coreference", "relation"):
            counts = {
                k: sum(r["metrics"][key][k] for r in selected)
                for k in ("tp", "predicted", "gold")
            }
            counts["micro_f1"] = (
                2 * counts["tp"] / max(1, counts["predicted"] + counts["gold"])
            )
            counts["macro_f1"] = float(
                np.mean([r["metrics"][key]["f1"] for r in selected])
            )
            values[key] = counts
        summary[arm] = dict(
            documents=len(selected),
            failures=sum(bool(r["failure"]) for r in selected),
            metrics=values,
        )
    by_id = defaultdict(dict)
    for r in records:
        by_id[r["id"]][r["arm"]] = r
    contrasts = {
        arm: {
            key: interval(
                [
                    r[arm]["metrics"][key]["f1"] - r["baseline"]["metrics"][key]["f1"]
                    for r in by_id.values()
                ]
            )
            for key in ("span", "coreference", "relation")
        }
        for arm in ARMS[1:]
    }
    save(
        output / "results.json",
        dict(
            split=split,
            selection=selection,
            summary=summary,
            contrasts=contrasts,
            records=records,
            full_semantic_gate="BLOCKED_ANNOTATION",
            mapping=PREDICATE_MAPPING,
        ),
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--chunks", action="store_true")
    p.add_argument("--selection", default="ranked")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    chunks(a.split, a.output) if a.chunks else run(
        a.split, a.output, a.runtime, a.selection
    )
