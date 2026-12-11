"""Matched positive supervision, structural existence, and native proposal readback."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from perception.atom_pipeline import AtomPipeline, seed_atoms
from perception.atomspace import AtomSpace, variable as V
from perception.context_relations import relation_rows, proposal_atoms, RelationScorer
from perception.event_relations import (
    event_features,
    pair_evidence,
    event_pairs,
    existence_atoms,
    WIDTHS,
)
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_evaluate import prf, sets
from .cycle10_relations import load, targets
from .cycle11_common import cohort, message, interval, ROOT


def train(cache, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = LatticeExtractor()
    arrays = {k: [] for k in WIDTHS}
    labels = []
    sources = []
    failed = []
    for i, row in enumerate(cohort("train")):
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        if header.get("failure"):
            failed.append(dict(id=row["id"], failure=header["failure"]))
            continue
        record, vectors, doc = load(i, row, cache, extractor)
        spec = record["specs"]["gold"]
        labs, _, _ = targets(spec, row["labels"], True)
        eligible = [k for k, l in enumerate(labs) if l]
        for kind in WIDTHS:
            arrays[kind].extend(
                event_features(message(row), doc, spec, vectors, kind)[eligible]
            )
        labels.extend(labs[k] for k in eligible)
        sources.extend([row["id"]] * len(eligible))
    fits = {}
    for kind, values in arrays.items():
        x = np.asarray(values)
        np.savez_compressed(output / f"{kind}-training.npz", x=x)
        for mode in ("prototype", "linear"):
            scorer = RelationScorer(mode).fit(x, labels)
            path = output / f"{kind}-{mode}.npz"
            scorer.save(path)
            fits[kind + "-" + mode] = dict(
                sha256=sha(path),
                features=x.shape[1],
                examples=len(x),
                classes=scorer.classes,
            )
    save(output / "training-labels.json", dict(labels=labels, sources=sources))
    save(
        output / "fits.json",
        dict(
            fits=fits,
            attempted_training_documents=len(cohort("train")),
            failed_training_inputs=failed,
            supervision="Identical annotated positives from frozen gold pair generation in all six fits; absent annotation is not negative",
            calibration="UNAVAILABLE",
            encoder_contract=json.loads((Path(cache) / "summary.json").read_text())[
                "contracts"
            ]["bge"],
            feature_contracts=WIDTHS,
        ),
    )
    print(json.dumps(dict(fits=fits, failed_training_inputs=failed)))


def make_spec(msg, doc, spec, pairs, counts):
    _, lookup = relation_rows(msg, doc, spec["rows"], pairs)
    return dict(rows=spec["rows"], pairs=pairs, lookup=lookup, counts=counts)


def recognition(record, vectors, doc, gold):
    """All unique occurrences, including NIL and missing automatic spans."""
    spans, cluster, _, _ = sets(gold)
    spans = sorted(spans)
    automatic = {tuple(r["components"][0]) for r in record["specs"]["role"]["rows"]}
    vector_by = {
        tuple(r["components"][0]): vectors[r["id"]]
        for r in record["rows"]
        if len(r["components"]) == 1
    }
    output = {
        m: dict(
            occurrences=len(spans),
            antecedent_queries=0,
            retrieval_misses=0,
            correct=0,
            rr_sum=0.0,
            nil_gold=0,
            nil_correct=0,
            missing_mentions=0,
        )
        for m in ["lexical", "native", "graph", "fused"]
    }
    curve = []
    for i, span in enumerate(spans):
        prior = spans[:i]
        positives = [s for s in prior if cluster[s] & cluster[span]]
        candidates = [s for s in prior if s in automatic][-32:]
        observed = span in automatic
        current = doc.char_span(*span, alignment_mode="expand")
        scores = []
        for c in candidates:
            old = doc.char_span(*c, alignment_mode="expand")
            lex = float(
                doc.text[span[0] : span[1]].casefold()
                == doc.text[c[0] : c[1]].casefold()
            )
            cosine = (
                float(vector_by[span] @ vector_by[c])
                if span in vector_by and c in vector_by
                else 0.0
            )
            graph = float(bool(current and old and current.root.dep_ == old.root.dep_))
            scores.append(
                dict(
                    span=c,
                    lexical=lex,
                    native=cosine,
                    graph=graph,
                    fused=lex + cosine + 0.25 * graph,
                )
            )
        for method, value in output.items():
            value["antecedent_queries"] += bool(positives)
            value["nil_gold"] += not positives
            value["missing_mentions"] += not observed
            if not observed:
                value["retrieval_misses"] += bool(positives)
                continue
            ranked = sorted(scores, key=lambda r: (-r[method], r["span"]))
            positive_ranks = [
                n + 1 for n, r in enumerate(ranked) if r["span"] in positives
            ]
            value["retrieval_misses"] += bool(positives) and not positive_ranks
            value["rr_sum"] += 1 / min(positive_ranks) if positive_ranks else 0
            # NIL is a structural absence decision, not a calibrated threshold.
            choose = (
                ranked[0]["span"]
                if ranked and (method == "native" or ranked[0][method] > 0)
                else None
            )
            value["correct"] += bool(positives) and choose in positives
            value["nil_correct"] += (not positives) and choose is None
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
            ranked = sorted(scores, key=lambda r: (-r["fused"], r["span"]))
            accept = bool(observed and ranked and ranked[0]["fused"] >= threshold)
            curve.append(
                dict(
                    threshold=threshold,
                    accepted=accept,
                    correct=bool(accept and ranked[0]["span"] in positives),
                    gold_link=bool(positives),
                )
            )
    return dict(
        methods=output,
        coverage_risk=curve,
        scope="All gold unique occurrences; missed automatic spans and candidate misses remain denominators; raw score thresholds are descriptive, not calibrated operating points",
    )


def evaluate(split, cache, fits, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fits = Path(fits)
    extractor = LatticeExtractor()
    records = []
    recognition_rows = []
    models = {
        name: RelationScorer.load(fits / (name + ".npz"))
        for name in [
            "frozen-prototype",
            "frozen-linear",
            "simple-linear",
            "trigger-linear",
        ]
    }
    failed_inputs = []
    for index, row in enumerate(cohort(split)):
        began = time.perf_counter()
        header = json.loads((Path(cache) / f"{index}.json").read_text())
        if header.get("failure"):
            failed_inputs.append(dict(id=row["id"], failure=header["failure"]))
            gold = sets(row["labels"])[3]
            for endpoints in ("gold", "ranked", "role"):
                for arm in (
                    "pairwise-frozen-prototype",
                    "pairwise-frozen-linear",
                    "pairwise-simple-linear",
                    "pairwise-trigger-linear",
                    "event-trigger-linear",
                    "existence-filtered-linear",
                    "gold-predicate-auto-candidates",
                ):
                    records.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            endpoints=endpoints,
                            arm=arm,
                            relation=prf(set(), gold),
                            positive=prf(set(), gold),
                            candidate_coverage=0,
                            gold_relations=len(gold),
                            candidate_pairs=0,
                            unverified_predictions=0,
                            direction_errors=0,
                            annotation_relative_existence=prf(
                                set(), {(h, t) for h, _, t in gold}
                            ),
                            structural_states={},
                            pair_counts={},
                            native=None,
                            failure=header["failure"],
                        )
                    )
            continue
        record, vectors, doc = load(index, row, cache, extractor)
        msg = message(row)
        recognition_rows.append(
            dict(
                id=row["id"],
                source=row["source"],
                **recognition(record, vectors, doc, row["labels"]),
            )
        )
        for endpoints in ("gold", "ranked", "role"):
            base = record["specs"][endpoints]
            ep, ec = event_pairs(doc, base["rows"])
            event_spec = make_spec(msg, doc, base, ep, ec)
            evidence = pair_evidence(msg, doc, base["rows"], base["pairs"])
            filtered = [
                p for p, e in zip(base["pairs"], evidence) if e["state"] == "UNKNOWN"
            ]
            filtered_spec = make_spec(
                msg,
                doc,
                base,
                filtered,
                dict(generated=len(base["pairs"]), retained=len(filtered), limit=256),
            )
            treatments = [
                ("pairwise-frozen-prototype", base, "frozen-prototype", "frozen"),
                ("pairwise-frozen-linear", base, "frozen-linear", "frozen"),
                ("pairwise-simple-linear", base, "simple-linear", "simple"),
                ("pairwise-trigger-linear", base, "trigger-linear", "trigger"),
                ("event-trigger-linear", event_spec, "trigger-linear", "trigger"),
                (
                    "existence-filtered-linear",
                    filtered_spec,
                    "trigger-linear",
                    "trigger",
                ),
                ("gold-predicate-auto-candidates", event_spec, "ORACLE", "trigger"),
            ]
            for arm, spec, model_name, kind in treatments:
                labels, clusters, gold = targets(
                    spec, row["labels"], endpoints == "gold"
                )
                covered = {
                    (h, p, t)
                    for i, j in spec["pairs"]
                    for h, p, t in gold
                    if h in clusters[i] and t in clusters[j]
                }
                x = event_features(msg, doc, spec, vectors, kind)
                predictions = (
                    models[model_name].predict(x)
                    if model_name != "ORACLE"
                    else [(l[0] if l else "UNKNOWN", 0.0) for l in labels]
                )
                exist = pair_evidence(msg, doc, spec["rows"], spec["pairs"])
                with AtomSpace(
                    output / "stores" / f"{index}-{endpoints}-{arm}", runtime
                ) as s:
                    s.apply("seed", seed_atoms())
                    AtomPipeline(s, extractor).run(msg, Budget(30, 1), 0)
                    s.apply(
                        "relation-candidates",
                        [
                            *proposal_atoms(
                                msg,
                                spec["rows"],
                                spec["pairs"],
                                predictions,
                                f"cycle11-{kind}-{model_name}",
                            ),
                            *existence_atoms(msg, spec["rows"], spec["pairs"], exist),
                        ],
                    )
                    returned = s.query(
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
                        if expr[1] == "predicate:UNKNOWN":
                            continue
                        for h in by_occ[expr[2][2]] or {"UNMATCHED:" + expr[2][2]}:
                            for t in by_occ[expr[3][2]] or {"UNMATCHED:" + expr[3][2]}:
                                predicted.add((h, expr[1].split(":")[-1], t))
                    native = dict(
                        atoms=s.stats(),
                        active_support=len(s.atoms("Active")),
                        returned_candidates=len(returned),
                    )
                    assert native["active_support"] == 0
                pp = {
                    (k, p)
                    for k, (labs, (p, _)) in enumerate(zip(labels, predictions))
                    if labs
                }
                pg = {(k, l) for k, labs in enumerate(labels) for l in labs}
                directed = {(h, t) for h, _, t in gold}
                predicted_pairs = {(h, t) for h, _, t in predicted}
                records.append(
                    dict(
                        id=row["id"],
                        source=row["source"],
                        endpoints=endpoints,
                        arm=arm,
                        relation=prf(predicted, gold),
                        positive=prf(pp, pg),
                        candidate_coverage=len(covered),
                        gold_relations=len(gold),
                        candidate_pairs=len(spec["pairs"]),
                        unverified_predictions=len(predicted - gold),
                        annotation_relative_existence=prf(predicted_pairs, directed),
                        direction_errors=sum(
                            (t, p, h) in gold for h, p, t in predicted - gold
                        ),
                        structural_states={
                            v: sum(e["state"] == v for e in exist)
                            for v in ["NONE", "UNKNOWN", "ABSTAIN"]
                        },
                        pair_counts=spec["counts"],
                        native=native,
                    )
                )
        if index % 8 == 0:
            print(
                json.dumps(
                    dict(
                        completed=index + 1,
                        split=split,
                        seconds=time.perf_counter() - began,
                    )
                ),
                flush=True,
            )
    summary = {}
    for endpoints in ("gold", "ranked", "role"):
        for arm in sorted({r["arm"] for r in records}):
            rows = [
                r for r in records if r["endpoints"] == endpoints and r["arm"] == arm
            ]
            summary[endpoints + "-" + arm] = dict(
                documents=len(rows),
                macro_f1=float(np.mean([r["relation"]["f1"] for r in rows])),
                positive_macro_f1=float(np.mean([r["positive"]["f1"] for r in rows])),
                counts={
                    k: sum(r["relation"][k] for r in rows)
                    for k in ("tp", "predicted", "gold")
                },
                candidate_coverage=sum(r["candidate_coverage"] for r in rows),
                candidate_pairs=sum(r["candidate_pairs"] for r in rows),
            )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summary,
            records=records,
            recognition=recognition_rows,
            failed_inputs=failed_inputs,
            recognition_status="BLOCKED_MISSING_INPUT"
            if failed_inputs
            else "COMPLETE_POPULATION",
            missing_policy="Encoding failures retain zero predictions and all relation gold; conditional positive-classification comparison is blocked if any input failed",
            feature_contracts=WIDTHS,
            annotation_scope="Positive-unlabeled diagnostics; absent labels and rejected frame candidates are not certified negatives",
            calibration="UNAVAILABLE",
            feature_scope="Frozen398 uses same-context between/head pools; simple256 uses endpoints/difference/product; trigger338 adds exact trigger-head pool, role flags and scope indicators. No new query encodings.",
        ),
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--split", default="development")
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fits", default=".semantic/cycle-11/relation-fits")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    train(a.cache, a.output) if a.train else evaluate(
        a.split, a.cache, a.fits, a.output, a.runtime
    )
