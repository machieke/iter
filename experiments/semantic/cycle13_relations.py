"""Matched positive predicate fits and native complementary-channel proposals."""

import argparse
import json
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from perception.atomspace import AtomSpace, identity, variable as V
from perception.context_relations import RelationScorer, features
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle9_evaluate import prf, sets
from .cycle10_relations import load, targets
from .cycle13_common import cohort, message
from .cycle13_relation_fits import transform


def train(cache, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = LatticeExtractor()
    xx = []
    yy = []
    sources = []
    failed = []
    for i, row in enumerate(cohort("train")):
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        if header["failure"]:
            failed.append(dict(id=row["id"], failure=header["failure"]))
            continue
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
    for mode in ["prototype", "linear"]:
        scorer = RelationScorer(mode).fit(x, yy)
        path = output / f"{mode}.npz"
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
            failed_training_inputs=failed,
            attempted=len(cohort("train")),
            supervision="Same annotated positive pairs only; missing labels are not negative",
            calibration="UNAVAILABLE",
            encoder_contract=json.loads((Path(cache) / "summary.json").read_text())[
                "contract"
            ],
        ),
    )


def evaluate(split, cache, fits, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reg = json.loads(
        Path(
            "docs/semantic-perception/cycle-13-registration-selection.json"
        ).read_text()
    )
    ex = RegistrationLattice(reg["policy"], reg["cap"])
    base = LatticeExtractor()
    models = {
        mode: RelationScorer.load(Path(fits) / f"{mode}.npz")
        for mode in ["prototype", "linear"]
    }
    variants = json.loads(
        Path(".semantic/cycle-13/relation-variants/fits.json").read_text()
    )["fits"]
    models.update(
        {name: RelationScorer.load(v["path"]) for name, v in variants.items()}
    )
    records = []
    for index, row in enumerate(cohort(split)):
        m = message(row)
        header = json.loads((Path(cache) / f"{index}.json").read_text())
        gold = sets(row["labels"])[3]
        if not header["failure"]:
            record, vectors, _ = load(index, row, cache, base)
        else:
            record = header
            vectors = {}
        with AtomSpace(output / "stores" / str(index), runtime) as space:
            p = LazyPipeline(space, ex)
            p.register(m, Budget(120, 0))
            native = {r["id"] for r in p.rows(m.message_id)}
            for name in [
                "ranked",
                "lazy",
                "gold",
                "union",
                "global",
                "local",
                "lexical",
                "semantic",
                "hybrid",
                "random",
            ]:
                spec = record["specs"].get(name)
                failure = header["failure"]
                labs, clusters, expected = (
                    targets(spec, row["labels"], name == "gold")
                    if spec
                    else ([], [], gold)
                )
                covered = set()
                if spec:
                    for i, j in spec["pairs"]:
                        if (
                            name not in {"baseline", "gold"}
                            and not {spec["rows"][i]["id"], spec["rows"][j]["id"]}
                            <= native
                        ):
                            raise ValueError(
                                "Automatic pair endpoint absent from native registration"
                            )
                        covered.update(
                            (h, label, t)
                            for h, label, t in gold
                            if h in clusters[i] and t in clusters[j]
                        )
                x = (
                    features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
                    if spec and not failure
                    else None
                )
                for mode in [*models, "gold-predicate"]:
                    arm = name + "/" + mode
                    predictions = []
                    if spec and not failure:
                        predictions = (
                            models[mode].predict(transform(x, mode))
                            if mode in models
                            else [
                                (label[0], 1.0) if label else ("UNKNOWN", 0.0)
                                for label in labs
                            ]
                        )
                    additions = []
                    for k, ((i, j), (label, score)) in enumerate(
                        zip(spec["pairs"] if spec else [], predictions)
                    ):
                        additions.append(
                            [
                                "Proposal",
                                identity("relation-cell", m.message_id, arm, k),
                                "RELATION_COMPARISON",
                                m.message_id,
                                [
                                    arm,
                                    spec["rows"][i]["id"],
                                    spec["rows"][j]["id"],
                                    label,
                                    float(score),
                                ],
                                "UNCALIBRATED_NOT_SUPPORT",
                            ]
                        )
                    payload = [a[4][1:] for a in additions]
                    cell_id = identity("relation-cell", m.message_id, arm)
                    space.apply(
                        cell_id,
                        [
                            [
                                "Proposal",
                                cell_id,
                                "RELATION_COMPARISON_BATCH",
                                m.message_id,
                                [arm, payload],
                                "UNCALIBRATED_NOT_SUPPORT",
                            ]
                        ],
                    )
                    readback = space.query(
                        [
                            "Proposal",
                            cell_id,
                            "RELATION_COMPARISON_BATCH",
                            m.message_id,
                            [arm, V("rows")],
                            "UNCALIBRATED_NOT_SUPPORT",
                        ],
                        V("rows"),
                    )
                    values = [[a, b, label] for a, b, label, score in readback[0]]
                    byid = (
                        {r["id"]: n for n, r in enumerate(spec["rows"])} if spec else {}
                    )
                    predicted = set()
                    for a, b, label in values:
                        if label == "UNKNOWN":
                            continue
                        ii, jj = byid[a], byid[b]
                        for h in clusters[ii] or {"unmatched:" + a}:
                            for t in clusters[jj] or {"unmatched:" + b}:
                                predicted.add((h, label, t))
                    eligible = [k for k, label in enumerate(labs) if label]
                    correct = (
                        sum(predictions[k][0] in labs[k] for k in eligible)
                        if predictions
                        else 0
                    )
                    # Matched positive-only top-1 accuracy, separate from end-to-end annotation-relative F1.
                    records.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            arm=arm,
                            relation=prf(predicted, gold),
                            candidate_coverage=len(covered),
                            gold_relations=len(gold),
                            candidate_count=len(values),
                            conditional_correct=correct,
                            conditional_positives=len(eligible),
                            conditional_accuracy=correct / max(1, len(eligible)),
                            failure=failure,
                            unverified_predictions=len(predicted - gold),
                            counts=spec["counts"] if spec else {},
                        )
                    )
        save(output / f"{index}.json", [r for r in records if r["id"] == row["id"]])
        print(
            json.dumps(dict(completed=index + 1, failure=header["failure"])), flush=True
        )
    summary = {}
    for arm in sorted({r["arm"] for r in records}):
        group = [r for r in records if r["arm"] == arm]
        total = {
            k: sum(r["relation"][k] for r in group) for k in ["tp", "predicted", "gold"]
        }
        summary[arm] = dict(
            documents=len(group),
            macro_f1=float(np.mean([r["relation"]["f1"] for r in group])),
            **total,
            candidate_coverage=sum(r["candidate_coverage"] for r in group),
            candidates=sum(r["candidate_count"] for r in group),
            macro_candidate_recall=float(
                np.mean(
                    [
                        r["candidate_coverage"] / max(1, r["gold_relations"])
                        for r in group
                    ]
                )
            ),
            macro_positive_accuracy=float(
                np.mean([r["conditional_accuracy"] for r in group])
            ),
            micro_precision=total["tp"] / max(1, total["predicted"]),
            micro_recall=total["tp"] / max(1, total["gold"]),
        )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summary,
            records=records,
            scope="Native registered endpoints and batched comparison readback with cached exact-contract classifier; production per-pair operation cost is separate; positives-only supervision; missing labels unverified; no full contextual graph score",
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
