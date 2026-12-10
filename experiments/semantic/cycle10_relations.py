"""Human component relation diagnostics using cached shared-context token pools."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from perception.atom_pipeline import AtomPipeline, seed_atoms
from perception.atomspace import AtomSpace, variable as V
from perception.context_relations import (
    features,
    RelationScorer,
    proposal_atoms,
    PREDICATE_MAPPING,
)
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_evaluate import sets, prf
from .cycle10_common import cohort, message, interval, ROOT


def load(index, row, cache, extractor):
    cache = Path(cache)
    record = json.loads((cache / (str(index) + ".json")).read_text())
    if (
        record["id"] != row["id"]
        or sha(cache / (str(index) + ".npz")) != record["array_sha256"]
    ):
        raise ValueError("Frozen cached feature source mismatch")
    with np.load(cache / (str(index) + ".npz"), allow_pickle=False) as arrays:
        vectors = {r["id"]: v for r, v in zip(record["rows"], arrays["bge"])}
    doc = extractor.parse(message(row))
    for spec in record["specs"].values():
        for r in spec["rows"]:
            span = doc.char_span(*r["components"][0], alignment_mode="expand")
            r["dependency"] = span.root.dep_ if span else "UNKNOWN"
    return record, vectors, doc


def targets(spec, gold, oracle=False):
    _, lookup, _, relations = sets(gold)
    clusters = [
        {i} if oracle else lookup.get(tuple(r["components"][0]), set())
        for i, r in enumerate(spec["rows"])
    ]
    labels = [
        sorted({p for h, p, t in relations if h in clusters[i] and t in clusters[j]})
        for i, j in spec["pairs"]
    ]
    return labels, clusters, relations


def train(cache, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = LatticeExtractor()
    xx = []
    yy = []
    sources = []
    for i, row in enumerate(cohort("train")):
        record, vectors, _ = load(i, row, cache, extractor)
        spec = record["specs"]["gold"]
        x = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
        labels, _, _ = targets(spec, row["labels"], True)
        for values, label in zip(x, labels):
            if label:
                xx.append(values)
                yy.append(label)
                sources.append(row["id"])
    x = np.asarray(xx)
    np.savez_compressed(output / "training-features.npz", x=x)
    save(output / "training-labels.json", dict(labels=yy, sources=sources))
    fits = {}
    for mode in ("prototype", "linear"):
        scorer = RelationScorer(mode).fit(x, yy)
        path = output / (mode + ".npz")
        scorer.save(path)
        fits[mode] = dict(
            sha256=sha(path),
            classes=scorer.classes,
            examples=len(x),
            features=x.shape[1],
        )
    save(
        output / "fits.json",
        dict(
            fits=fits,
            supervision="Same annotated positive pairs; absence is UNKNOWN, no negative labels manufactured",
            calibration="UNAVAILABLE",
            encoder_contract=json.loads((Path(cache) / "summary.json").read_text())[
                "contracts"
            ]["bge"],
        ),
    )
    print(json.dumps(fits))


def recognition(record, vectors, doc, gold):
    mentions = sorted(record["mentions"], key=lambda x: x["components"])
    rows = []
    for i, mention in enumerate(mentions):
        prior = mentions[max(0, i - 32) : i]
        positives = [m for m in mentions[:i] if m["entity"] == mention["entity"]]
        if not positives:
            continue

        def surface(m):
            return doc.text[slice(*m["components"][0])].casefold()

        def typ(m):
            s = doc.char_span(*m["components"][0], alignment_mode="expand")
            return s.root.ent_type_ if s else ""

        candidates = []
        for m in prior:
            cosine = float(vectors[mention["id"]] @ vectors[m["id"]])
            lex = float(surface(m) == surface(mention))
            compatible = float(bool(typ(m)) and typ(m) == typ(mention))
            candidates.append(
                dict(
                    entity=m["entity"],
                    id=m["id"],
                    lexical=lex,
                    native=cosine,
                    graph=lex + 0.5 * compatible,
                    fused=cosine + lex + 0.5 * compatible,
                )
            )
        row = dict(
            candidate_hit=any(m["entity"] == mention["entity"] for m in prior),
            eligible=True,
        )
        for method in ("lexical", "native", "graph", "fused"):
            ranked = sorted(candidates, key=lambda c: (-c[method], c["id"]))
            rank = next(
                (
                    k + 1
                    for k, c in enumerate(ranked)
                    if c["entity"] == mention["entity"]
                ),
                None,
            )
            row[method] = dict(
                correct=bool(ranked and ranked[0]["entity"] == mention["entity"]),
                rr=1 / rank if rank else 0,
            )
        rows.append(row)
    return dict(
        eligible=len(rows),
        candidate_hits=sum(r["candidate_hit"] for r in rows),
        methods={
            m: dict(
                correct=sum(r[m]["correct"] for r in rows),
                mrr=float(np.mean([r[m]["rr"] for r in rows])) if rows else 0,
            )
            for m in ("lexical", "native", "graph", "fused")
        },
        scope="Gold mention antecedent candidate retrieval; scores do not merge referents",
    )


def evaluate(split, cache, fits, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = LatticeExtractor()
    models = {
        m: RelationScorer.load(Path(fits) / (m + ".npz"))
        for m in ("prototype", "linear")
    }
    records = []
    recognition_rows = []
    for index, row in enumerate(cohort(split)):
        record, vectors, doc = load(index, row, cache, extractor)
        recognition_rows.append(
            dict(id=row["id"], **recognition(record, vectors, doc, row["labels"]))
        )
        for endpoints in ("gold", "ranked"):
            spec = record["specs"][endpoints]
            x = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
            labels, clusters, gold = targets(spec, row["labels"], endpoints == "gold")
            covered = {
                (h, p, t)
                for i, j in spec["pairs"]
                for h, p, t in gold
                if h in clusters[i] and t in clusters[j]
            }
            for mode, model in models.items():
                predictions = model.predict(x)
                with AtomSpace(
                    output / "stores" / (str(index) + "-" + endpoints + "-" + mode),
                    runtime,
                ) as space:
                    # Candidates are inserted into the same actual native backend,
                    # separate from asserted/parsed observations and independent support.
                    msg = message(row)
                    space.apply("seed", seed_atoms())
                    AtomPipeline(space, extractor).run(msg, Budget(30, 1), 0)
                    additions = proposal_atoms(
                        msg,
                        spec["rows"],
                        spec["pairs"],
                        predictions,
                        "bge-layer24-relation398-" + mode,
                    )
                    space.apply("relation-candidates", additions)
                    returned = space.query(
                        [
                            "Proposal",
                            V("id"),
                            "RELATION_CANDIDATE",
                            msg.message_id,
                            V("data"),
                            "UNCALIBRATED_NOT_INDEPENDENT_EVIDENCE",
                        ],
                        V("data"),
                    )
                    by_occ = {r["id"]: c for r, c in zip(spec["rows"], clusters)}
                    predicted = set()
                    for expr, _, _ in returned:
                        for h in by_occ[expr[2][2]] or {"UNMATCHED:" + expr[2][2]}:
                            for t in by_occ[expr[3][2]] or {"UNMATCHED:" + expr[3][2]}:
                                predicted.add((h, expr[1].split(":")[-1], t))
                    positive_pred = set()
                    positive_gold = set()
                    for k, (label, (pred, _)) in enumerate(zip(labels, predictions)):
                        if label:
                            positive_pred.add((k, pred))
                            positive_gold.update((k, l) for l in label)
                    native = dict(
                        candidates=len(returned),
                        active_support=len(space.atoms("Active")),
                        atoms=space.stats(),
                    )
                metrics = prf(predicted, gold)
                results = dict(
                    id=row["id"],
                    endpoints=endpoints,
                    model=mode,
                    relation=metrics,
                    annotated_positive=prf(positive_pred, positive_gold),
                    candidate_coverage=len(covered),
                    gold_relations=len(gold),
                    candidate_pairs=len(spec["pairs"]),
                    pair_generation=spec["counts"],
                    native=native,
                    unverified_predictions=len(predicted - gold),
                    unannotated_pairs=sum(not l for l in labels),
                    interpretation="Precision is annotation-relative, absent relations are not negative training labels",
                )
                records.append(results)
                save(
                    output / (str(index) + "-" + endpoints + "-" + mode + ".json"),
                    results,
                )
        if index % 8 == 0:
            print(json.dumps(dict(completed=index + 1, split=split)), flush=True)
    summary = {}
    for endpoints in ("gold", "ranked"):
        for mode in models:
            selected = [
                r for r in records if r["endpoints"] == endpoints and r["model"] == mode
            ]
            summary[endpoints + "-" + mode] = dict(
                documents=len(selected),
                macro_f1=float(np.mean([r["relation"]["f1"] for r in selected])),
                positive_macro_f1=float(
                    np.mean([r["annotated_positive"]["f1"] for r in selected])
                ),
                counts={
                    k: sum(r["relation"][k] for r in selected)
                    for k in ("tp", "predicted", "gold")
                },
                candidate_coverage=sum(r["candidate_coverage"] for r in selected),
                pairs=sum(r["candidate_pairs"] for r in selected),
            )
    contrasts = {}
    for endpoints in ("gold", "ranked"):
        p = [
            r
            for r in records
            if r["endpoints"] == endpoints and r["model"] == "prototype"
        ]
        l = [
            r for r in records if r["endpoints"] == endpoints and r["model"] == "linear"
        ]
        contrasts[endpoints] = interval(
            [b["relation"]["f1"] - a["relation"]["f1"] for a, b in zip(p, l)]
        )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summary,
            records=records,
            contrasts=contrasts,
            recognition=recognition_rows,
            full_semantic_gate="BLOCKED_ANNOTATION",
            supervision="Positive only; UNKNOWN preserved",
        ),
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fits", default=".semantic/cycle-10/relation-fits")
    p.add_argument("--split", choices=["development", "final"], default="development")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    train(a.cache, a.output) if a.train else evaluate(
        a.split, a.cache, a.fits, a.output, a.runtime
    )
