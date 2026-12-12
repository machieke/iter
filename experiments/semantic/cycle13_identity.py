"""Cached evidence comparisons on identical native occurrence universes."""

import argparse
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.atom_pipeline import seed_atoms
from perception.atomspace import AtomSpace, identity, variable as V
from perception.composition import CompositionalPipeline, RoleLattice
from perception.identity_ranking import choose_candidate, rank_candidates
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import ENTITY, RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_evaluate import score
from .cycle10_graphs import cluster_scores
from .cycle13_common import cohort, message

POLICIES = ["none", "lexical", "contextual", "learned", "fused", "selected", "joint"]


def pair_metric(predicted, gold):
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
        annotation_relative_false_merges=len(predicted - gold),
        false_splits=len(gold - predicted),
    )


def clusters(assigned, gold):
    # Secondary conventional gold-mention universe; primary pairs include all outputs.
    truth = [
        {((m["start"], m["end"]),) for m in c["mentions"]} for c in gold["clusters"]
    ]
    universe = set().union(*truth)
    groups = defaultdict(set)
    for span in universe:
        groups[assigned.get(span, ("missing", span))].add(span)
    predicted = list(groups.values())

    def pack(p, r):
        return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)

    bp = br = 0.0
    for span in universe:
        a = next(c for c in predicted if span in c)
        b = next(c for c in truth if span in c)
        bp += len(a & b) / len(a)
        br += len(a & b) / len(b)

    def muc(source, target):
        den = sum(len(c) - 1 for c in source)
        return (
            sum(len(c) - sum(bool(c & t) for t in target) for c in source) / den
            if den
            else 0.0
        )

    sim = np.array(
        [[2 * len(a & b) / (len(a) + len(b)) for b in truth] for a in predicted]
    )
    matched = 0.0
    if sim.size:
        a, b = linear_sum_assignment(-sim)
        matched = float(sim[a, b].sum())
    return dict(
        b_cubed=pack(bp / max(1, len(universe)), br / max(1, len(universe))),
        muc=pack(muc(predicted, truth), muc(truth, predicted)),
        ceaf_e=pack(matched / max(1, len(predicted)), matched / max(1, len(truth))),
        scope="Secondary gold-mention partitions; missing native mentions are singletons; end-to-end primary pair score counts all predicted mentions",
    )


def evaluate(native, bindings, rankings, gold):
    byid = {r["id"]: tuple(map(tuple, r["components"])) for r in native}
    gold_owner = {
        ((m["start"], m["end"]),): ci
        for ci, c in enumerate(gold["clusters"])
        for m in c["mentions"]
    }
    expected = {
        tuple(sorted(pair))
        for c in gold["clusters"]
        for pair in combinations(
            sorted({((m["start"], m["end"]),) for m in c["mentions"]}), 2
        )
    }
    groups = defaultdict(set)
    assigned = {}
    for oid, span in byid.items():
        # A tentative edge targets the occurrence-local referent; never follow another tentative edge.
        reference = bindings.get(oid) or oid
        assigned[span] = reference
        groups[reference].add(span)
    predicted = {
        tuple(sorted(pair))
        for group in groups.values()
        for pair in combinations(sorted(group), 2)
    }
    ranking = dict(
        occurrences=len(gold_owner),
        missing_mentions=0,
        antecedent_queries=0,
        candidate_misses=0,
        top1_correct=0,
        top8_correct=0,
        rr_sum=0.0,
        nil_gold=0,
        nil_correct=0,
        accepted=0,
        accepted_correct=0,
    )
    span_id = {span: oid for oid, span in byid.items()}
    for span, ci in sorted(gold_owner.items()):
        positive = {
            s for s, c in gold_owner.items() if c == ci and s[0][0] < span[0][0]
        }
        oid = span_id.get(span)
        ranking["missing_mentions"] += oid is None
        ranking["antecedent_queries"] += bool(positive)
        ranking["nil_gold"] += not positive
        candidates = rankings.get(oid, [])
        ranks = [i + 1 for i, c in enumerate(candidates) if byid.get(c[0]) in positive]
        ranking["candidate_misses"] += bool(positive) and not ranks
        ranking["top1_correct"] += bool(ranks and min(ranks) == 1)
        ranking["top8_correct"] += bool(ranks)
        ranking["rr_sum"] += 1 / min(ranks) if ranks else 0.0
        chosen = bindings.get(oid)
        ranking["nil_correct"] += not positive and oid is not None and chosen is None
        ranking["accepted"] += chosen is not None
        ranking["accepted_correct"] += (
            chosen is not None and byid.get(chosen) in positive
        )
    return dict(
        coreference=pair_metric(predicted, expected),
        clusters=clusters(assigned, gold),
        ranking=ranking,
    )


def run(split, cache, learned, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reg = json.loads(
        Path(
            "docs/semantic-perception/cycle-13-registration-selection.json"
        ).read_text()
    )
    ex = RegistrationLattice(reg["policy"], reg["cap"])
    baseline = RoleLattice()
    selection = (
        json.loads(Path("docs/semantic-perception/cycle-13-selection.json").read_text())
        if split == "final"
        else None
    )
    bounds = [selection["identity"]["bound"]] if selection else [8, 16, 32]
    from perception.joint_identity import rank as joint_rank
    from perception.semantic_selection import select, MentionRanker

    decision = json.loads(
        Path("docs/semantic-perception/cycle-13-selector-development.json").read_text()
    )["winner"]
    selector = (
        MentionRanker.load(
            Path(".semantic/cycle-13/selector-fits") / (decision["model"] + ".npz")
        )
        if decision["model"] != "heuristic"
        else None
    )
    records = []
    for i, row in enumerate(cohort(split)):
        m = message(row)
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        vectors = {}
        if not header["failure"]:
            assert sha(Path(cache) / f"{i}.npz") == header["array_sha256"]
            data = np.load(Path(cache) / f"{i}.npz", allow_pickle=False)["bge"]
            vectors = {r["id"]: v for r, v in zip(header["rows"], data)}
        model = json.loads((Path(learned) / f"{i}.json").read_text())
        links = model["links"]
        started = time.perf_counter()
        with AtomSpace(output / "stores" / str(i), runtime) as space:
            pipeline = LazyPipeline(space, ex)
            pipeline.register(m, Budget(120, 0))
            native = [
                r for r in pipeline.rows(m.message_id) if set(r["kinds"]) & ENTITY
            ]
            selected_ids, _, _, _ = select(
                ex.parse(m),
                pipeline.rows(m.message_id),
                ranker=selector,
                vectors=vectors,
                method=decision["method"],
                budget=decision["budget"],
                factor=decision["factor"],
            )
            for bound in sorted(set([16, *bounds])):
                for policy in POLICIES:
                    arm = f"{policy}/{bound}"
                    ranks = {}
                    atoms = []
                    for current in native:
                        prior = [
                            p
                            for p in native
                            if p["components"][0][0] < current["components"][0][0]
                        ]
                        rank, chosen, cost = joint_rank(
                            current, prior, vectors, links, policy, bound, selected_ids
                        )
                        if (
                            policy in {"selected", "joint"}
                            and current["id"] not in selected_ids
                        ):
                            rank, chosen = [], None
                        ranks[current["id"]] = rank
                        atoms.append(
                            [
                                "Proposal",
                                identity("binding-comparison", arm, current["id"]),
                                "BINDING_COMPARISON",
                                current["id"],
                                [arm, chosen or "UNRESOLVED"],
                                "TENTATIVE_NOT_SUPPORT",
                            ]
                        )
                    space.apply(identity("binding-cell", m.message_id, arm), atoms)
                    readback = space.query(
                        [
                            "Proposal",
                            V("p"),
                            "BINDING_COMPARISON",
                            V("o"),
                            [arm, V("c")],
                            "TENTATIVE_NOT_SUPPORT",
                        ],
                        [V("o"), V("c")],
                    )
                    bindings = {
                        oid: (c if c != "UNRESOLVED" else None) for oid, c in readback
                    }
                    metric = evaluate(native, bindings, ranks, row["labels"])
                    records.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            arm=arm,
                            **metric,
                            native_occurrences=len(native),
                            encoder_failure=header["failure"],
                            resolver_failure=model["failure"],
                            cost=cost,
                            scope="Same registered native universe; cached ranking and batched native tentative bindings; not production scheduling latency",
                        )
                    )
            # Candidate oracle still uses automatic native mentions and the locked bound.
            owners = {
                ((mm["start"], mm["end"]),): ci
                for ci, c in enumerate(row["labels"]["clusters"])
                for mm in c["mentions"]
            }
            ranks = {}
            bindings = {}
            for current in native:
                owner = owners.get(tuple(map(tuple, current["components"])))
                prior = [
                    p
                    for p in native
                    if p["components"][0][0] < current["components"][0][0]
                ]
                rank, _ = rank_candidates(
                    current, prior, vectors, links, "fused", max(bounds), 128
                )
                positives = [
                    c
                    for c in rank
                    if owner is not None
                    and owners.get(
                        tuple(
                            map(
                                tuple,
                                next(p for p in native if p["id"] == c[0])[
                                    "components"
                                ],
                            )
                        )
                    )
                    == owner
                ]
                ranks[current["id"]] = positives
                bindings[current["id"]] = positives[0][0] if positives else None
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm="gold-candidate-oracle",
                    **evaluate(native, bindings, ranks, row["labels"]),
                    scope="Oracle selection among bounded automatic candidates; no automatic quality claim",
                )
            )
            # Separate diagnostic: substitute gold mentions but retain automatic ranking.
            mention_ids = {r["id"] for r in header["mentions"]}
            oracle_rows = [
                dict(r, kinds=["NOUN_PHRASE"])
                for r in header["rows"]
                if r["id"] in mention_ids
            ]
            for r in oracle_rows:
                span = ex.parse(m).char_span(
                    r["components"][0][0],
                    r["components"][-1][1],
                    alignment_mode="expand",
                )
                t = span.root if span is not None else None
                r.update(
                    lexical=r["surface"].casefold(),
                    entity_type=t.ent_type_ or "UNKNOWN"
                    if t is not None
                    else "UNKNOWN",
                    number="Plural"
                    if t is not None and "Plur" in t.morph.get("Number")
                    else "Sing",
                )
            oracle_policy = "lexical"
            ranks, bindings = {}, {}
            for current in oracle_rows:
                prior = [
                    p
                    for p in oracle_rows
                    if p["components"][0][0] < current["components"][0][0]
                ]
                rank, _ = rank_candidates(
                    current, prior, vectors, links, oracle_policy, min(bounds)
                )
                ranks[current["id"]] = rank
                bindings[current["id"]] = choose_candidate(rank, oracle_policy)
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm="gold-mention-oracle",
                    **evaluate(oracle_rows, bindings, ranks, row["labels"]),
                    scope="Gold mentions only substituted; automatic ranking and tentative star assignment; not primary end-to-end",
                )
            )
        baseline.nlp = ex.nlp
        with AtomSpace(output / "baseline-stores" / str(i), runtime) as s:
            s.apply("seed", seed_atoms())
            p = CompositionalPipeline(s, baseline, identity_policy="strict")
            failure = None
            try:
                p.run(m, Budget(120, 5), 4)
            except Exception as error:
                failure = type(error).__name__ + ": " + str(error)
            value = score(s, row["labels"])
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm="frozen-strict64",
                    coreference=value["coreference"],
                    clusters=cluster_scores(s, row["labels"]),
                    failure=failure,
                )
            )
        save(output / f"{i}.json", [r for r in records if r["id"] == row["id"]])
        print(
            json.dumps(dict(completed=i + 1, seconds=time.perf_counter() - started)),
            flush=True,
        )
    summary = {}
    for arm in sorted({r["arm"] for r in records}):
        group = [r for r in records if r["arm"] == arm]
        total = {
            k: sum(r["coreference"][k] for r in group)
            for k in ["tp", "predicted", "gold"]
        }
        summary[arm] = dict(
            documents=len(group),
            macro_f1=float(np.mean([r["coreference"]["f1"] for r in group])),
            **total,
            micro_precision=total["tp"] / max(1, total["predicted"]),
            micro_recall=total["tp"] / max(1, total["gold"]),
        )
    save(
        output / "results.json",
        dict(split=split, summary=summary, records=records, calibration="UNAVAILABLE"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--learned", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.split, a.cache, a.learned, a.output, a.runtime)
