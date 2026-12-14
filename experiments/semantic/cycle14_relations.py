"""One evidence-interaction family and separated annotation-relative oracles."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.relation_evidence import fit, predict
from perception.context_relations import RelationScorer, features
from perception.atomspace import AtomSpace, identity, variable as V
from .cycle14_common import ROOT, cohort
from .cycle14_runtime import RUNTIME
from .cycle10_relations import targets
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle8_corpus import sha


def train(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    old = Path(".semantic/cycle-13/relation-fits")
    with np.load(old / "training-features.npz") as data:
        x = data["x"]
    labels = json.loads((old / "training-labels.json").read_text())
    fits = {}
    for regularization in [1, 10, 100]:
        for seed in [0, 1, 2]:
            name = f"evidence-{regularization}-{seed}"
            model = fit(x, labels["labels"], labels["sources"], regularization, seed)
            path = output / (name + ".npz")
            model.save(path)
            fits[name] = dict(
                path=str(path),
                sha256=sha(path),
                regularization=regularization,
                seed=seed,
                features=len(model.mean),
            )
    save(
        output / "fits.json",
        dict(
            fits=fits,
            examples=len(x),
            groups=len(set(labels["sources"])),
            training_feature_sha256=sha(old / "training-features.npz"),
            labels_sha256=sha(old / "training-labels.json"),
            source="Same pinned Cycle13 positive training pairs, reused compatible pools; no new inference",
            primary_seed=0,
        ),
    )
    print(json.dumps(dict(fits=len(fits), examples=len(x))))


def load_cache(split):
    name = (
        "neighborhoods-development-optimized"
        if split == "development"
        else "neighborhoods-final"
    )
    root = Path(".semantic/cycle-13") / name
    mapping = {json.loads(p.read_text())["id"]: p for p in root.glob("[0-9]*.json")}
    return root, mapping


def predicted_set(rows, clusters, predictions):
    out = set()
    for (i, j), labels in predictions:
        left = clusters[i] or {"missing:" + rows[i]["id"]}
        right = clusters[j] or {"missing:" + rows[j]["id"]}
        out.update((a, label, b) for a in left for b in right for label, _ in labels)
    return out


def run(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fits = json.loads((ROOT / "relation-fits/fits.json").read_text())["fits"]
    if split == "development":
        names = [n for n, v in fits.items() if v["seed"] == 0]
    else:
        names = [
            json.loads(
                Path("docs/semantic-perception/cycle-14-selection.json").read_text()
            )["relation"]["model"]
        ]
    models = {
        "reference": RelationScorer.load(".semantic/cycle-13/relation-fits/linear.npz"),
        **{n: RelationScorer.load(fits[n]["path"]) for n in names},
    }
    _, mapping = load_cache(split)
    records = []
    for index, row in enumerate(cohort(split)):
        path = mapping[row["id"]]
        header = json.loads(path.read_text())
        assert not header["failure"]
        assert sha(path.with_suffix(".npz")) == header["array_sha256"]
        with np.load(path.with_suffix(".npz")) as a:
            vectors = {r["id"]: v for r, v in zip(header["rows"], a["bge"])}
        spec = header["specs"]["global"]
        x = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
        labels, clusters, gold = targets(spec, row["labels"], False)
        with AtomSpace(output / "stores" / str(index), RUNTIME) as space:
            for name, model in models.items():
                values = (
                    [[(label, score)] for label, score in model.predict(x)]
                    if name == "reference"
                    else predict(model, x)
                )
                for oracle in [
                    "automatic",
                    "predicate-only",
                    "acceptance-only",
                    "joint",
                ]:
                    pp = []
                    for pair, auto, truth in zip(spec["pairs"], values, labels):
                        if oracle in {"acceptance-only", "joint"} and not truth:
                            continue
                        result = auto
                        if oracle in {"predicate-only", "joint"} and truth:
                            result = [
                                (truth[k] if k < len(truth) else label, score)
                                for k, (label, score) in enumerate(auto)
                            ]
                        pp.append((pair, result))
                    arm = name + "/" + oracle
                    adds = [
                        [
                            "Proposal",
                            identity("relation14-cell", row["id"], arm, k),
                            "RELATION_COMPARISON",
                            row["id"],
                            [
                                arm,
                                spec["rows"][i]["id"],
                                spec["rows"][j]["id"],
                                [[label, score] for label, score in predictions],
                            ],
                            "UNVERIFIED_NOT_SUPPORT",
                        ]
                        for k, ((i, j), predictions) in enumerate(pp)
                    ]
                    space.apply(
                        identity("relation14-publication", row["id"], arm), adds
                    )
                    native = space.query(
                        [
                            "Proposal",
                            V("p"),
                            "RELATION_COMPARISON",
                            row["id"],
                            [arm, V("a"), V("b"), V("v")],
                            "UNVERIFIED_NOT_SUPPORT",
                        ],
                        [V("a"), V("b"), V("v")],
                        1024,
                    )
                    byid = {r["id"]: i for i, r in enumerate(spec["rows"])}
                    projected = [((byid[a], byid[b]), v) for a, b, v in native]
                    predicted = predicted_set(spec["rows"], clusters, projected)
                    coverage = {
                        (a, label, b)
                        for (i, j) in spec["pairs"]
                        for a in clusters[i]
                        for b in clusters[j]
                        for label in {v[1] for v in gold}
                        if (a, label, b) in gold
                    }
                    eligible = sum(bool(t) for t in labels)
                    correct = sum(
                        bool(set(t) & {label for label, _ in v})
                        for t, v in zip(labels, values)
                    )
                    records.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            arm=arm,
                            relation=prf(predicted, gold),
                            candidate_recall=len(coverage) / max(1, len(gold)),
                            candidate_count=len(spec["pairs"]),
                            conditional_positive_correct=correct,
                            conditional_top1_correct=sum(
                                bool(t) and v[0][0] in t for t, v in zip(labels, values)
                            ),
                            conditional_positive_pairs=eligible,
                            prediction_slots=sum(len(p) for _, p in projected),
                            unknown_slots=sum(
                                label == "UNKNOWN"
                                for _, p in projected
                                for label, _ in p
                            ),
                            native_proposals=len(native),
                            support_assertions=0,
                            reused_cache_sha256=header["array_sha256"],
                            oracle_scope="Annotation-relative filtering only, not verified support"
                            if oracle in {"acceptance-only", "joint"}
                            else "Preserves all original pair admission and prediction slots"
                            if oracle == "predicate-only"
                            else "Automatic unverified alternatives",
                        )
                    )
        if index % 8 == 0:
            print(json.dumps(dict(split=split, completed=index + 1)), flush=True)
    summary = {}
    for arm in sorted({r["arm"] for r in records}):
        rows = [r for r in records if r["arm"] == arm]
        tp = sum(r["relation"]["tp"] for r in rows)
        n = sum(r["relation"]["predicted"] for r in rows)
        g = sum(r["relation"]["gold"] for r in rows)
        summary[arm] = dict(
            documents=len(rows),
            macro_f1=float(np.mean([r["relation"]["f1"] for r in rows])),
            micro_precision=tp / max(1, n),
            micro_recall=tp / max(1, g),
            tp=tp,
            predicted=n,
            gold=g,
            candidate_recall=float(np.mean([r["candidate_recall"] for r in rows])),
            positive_accuracy=sum(r["conditional_positive_correct"] for r in rows)
            / max(1, sum(r["conditional_positive_pairs"] for r in rows)),
            positive_top1_accuracy=sum(r["conditional_top1_correct"] for r in rows)
            / max(1, sum(r["conditional_positive_pairs"] for r in rows)),
        )
    save(
        output / "results.json",
        dict(
            split=split,
            records=records,
            summary=summary,
            forwards=0,
            scope="Cached matched global plan classification plus actual native proposal publication/readback; complete integrated pipeline separately measured. Exposed final is regression only.",
        ),
    )
    if split == "development":
        name = max(
            names,
            key=lambda n: (
                summary[n + "/automatic"]["macro_f1"],
                summary[n + "/automatic"]["positive_accuracy"],
                fits[n]["regularization"],
            ),
        )
        save(
            "docs/semantic-perception/cycle-14-relation-development.json",
            dict(
                model=name,
                summary=summary,
                selection="Development relation macroF1, conditional positive accuracy, larger regularization",
                independent_support="BLOCKED_ANNOTATION",
            ),
        )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--split")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    train(a.output) if a.train else run(a.split, a.output)
