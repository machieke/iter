"""Frozen relation scorers, matched emission budgets and native count reconciliation."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.context_relations import RelationScorer, features
from perception.relation_evidence import evidence_features
from perception.atomspace import AtomSpace, identity, variable as V
from .cycle15_common import OLD, cohort
from .cycle14_runtime import RUNTIME
from .cycle14_relations import load_cache, predicted_set
from .cycle10_relations import targets
from .cycle11_evaluate import aggregate
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle8_corpus import sha


def ranked(model, x, evidence=False):
    z = ((evidence_features(x) if evidence else x) - model.mean) / model.scale
    scores = z @ model.weight
    return [
        [
            (model.classes[i], float(v[i]))
            for i in sorted(range(len(v)), key=lambda i: (-v[i], model.classes[i]))[:2]
        ]
        for v in scores
    ]


def budget(values, k):
    """Positive score threshold for both, at most k/pair and 256 total triples."""
    left = 256
    result = []
    for row in values:
        proposed = [v for v in row[:k] if v[1] > 0][:left]
        result.append(proposed)
        left -= len(proposed)
    return result


def run(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    models = {
        "reference": RelationScorer.load(".semantic/cycle-13/relation-fits/linear.npz"),
        "evidence": RelationScorer.load(OLD / "relation-fits/evidence-100-0.npz"),
    }
    _, mapping = load_cache(split)
    records = []
    for index, row in enumerate(cohort(split, dataset="component")):
        path = mapping[row["id"]]
        header = json.loads(path.read_text())
        assert sha(path.with_suffix(".npz")) == header["array_sha256"]
        with np.load(path.with_suffix(".npz")) as z:
            vectors = {r["id"]: v for r, v in zip(header["rows"], z["bge"])}
        with AtomSpace(output / "stores" / str(index), RUNTIME) as space:
            for plan in ["global", "gold"]:
                spec = header["specs"][plan]
                x = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
                labels, clusters, gold = targets(spec, row["labels"], plan == "gold")
                gold_pairs = {(a, b) for a, _, b in gold}
                for name, model in models.items():
                    all_values = ranked(model, x, name == "evidence")
                    for k in [1, 2] if plan == "global" else [1]:
                        values = budget(all_values, k)
                        for oracle in (
                            ["automatic", "predicate-only", "acceptance-only", "joint"]
                            if plan == "global"
                            else ["gold-endpoints"]
                        ):
                            pp = []
                            for pair, auto, truth in zip(spec["pairs"], values, labels):
                                if oracle in {"acceptance-only", "joint"} and not truth:
                                    continue
                                result = auto
                                if oracle in {"predicate-only", "joint"} and truth:
                                    result = [
                                        (truth[i] if i < len(truth) else label, score)
                                        for i, (label, score) in enumerate(auto)
                                    ]
                                pp.append((pair, result))
                            arm = f"{name}/top{k}/{oracle}"
                            adds = [
                                [
                                    "Proposal",
                                    identity("relation15", row["id"], arm, n),
                                    "RELATION_COMPARISON_V15",
                                    row["id"],
                                    [
                                        arm,
                                        i,
                                        j,
                                        [[label, score] for label, score in vals],
                                        "UNKNOWN_SCOPE",
                                        "ABSTAIN_SUPPORT",
                                    ],
                                    "HYPOTHESES_NOT_SUPPORT",
                                ]
                                for n, ((i, j), vals) in enumerate(pp)
                            ]
                            space.apply(
                                identity("relation15-publish", row["id"], arm), adds
                            )
                            native = space.query(
                                [
                                    "Proposal",
                                    V("p"),
                                    "RELATION_COMPARISON_V15",
                                    row["id"],
                                    [
                                        arm,
                                        V("i"),
                                        V("j"),
                                        V("values"),
                                        "UNKNOWN_SCOPE",
                                        "ABSTAIN_SUPPORT",
                                    ],
                                    "HYPOTHESES_NOT_SUPPORT",
                                ],
                                [V("i"), V("j"), V("values")],
                                4096,
                            )
                            projected = [((i, j), v) for i, j, v in native]
                            assert sorted(
                                (tuple(pair), tuple(vals)) for pair, vals in pp
                            ) == sorted(
                                (pair, tuple(tuple(v) for v in vals))
                                for pair, vals in projected
                            )
                            pred = predicted_set(spec["rows"], clusters, projected)
                            records.append(
                                dict(
                                    id=row["id"],
                                    source=row["source"],
                                    arm=arm,
                                    plan=plan,
                                    relation=prf(pred, gold),
                                    candidate_pairs=len(spec["pairs"]),
                                    native_pairs=len(native),
                                    emitted_triples=sum(len(v) for _, v in projected),
                                    accepted_slots=sum(len(v) for _, v in projected),
                                    abstained_pairs=sum(not v for _, v in projected),
                                    total_budget=256,
                                    supported_labels=0,
                                    support_status="BLOCKED_ANNOTATION",
                                    native_cached_counts_exact=True,
                                    conditional_positive_pairs=sum(
                                        bool(t) for t in labels
                                    ),
                                    conditional_top1_correct=sum(
                                        bool(t) and v[0][0] in t
                                        for t, v in zip(labels, all_values)
                                    ),
                                    conditional_top2_hit=sum(
                                        bool(set(t) & {label for label, _ in v})
                                        for t, v in zip(labels, all_values)
                                    ),
                                    conditional_emitted_hit=sum(
                                        bool(set(t) & {label for label, _ in v})
                                        for t, v in zip(labels, values)
                                    ),
                                    unmatched_endpoint_triples=sum(
                                        str(a).startswith("missing:")
                                        or str(b).startswith("missing:")
                                        for a, _, b in pred
                                    ),
                                    reversed=sum(
                                        (b, label, a) in gold
                                        for a, label, b in pred - gold
                                    ),
                                    wrong_predicate=sum(
                                        (a, b) in gold_pairs for a, _, b in pred - gold
                                    ),
                                    unannotated_pairs=sum(
                                        (a, b) not in gold_pairs for a, _, b in pred
                                    ),
                                    oracle_scope="Annotation-relative acceptance filtering; no supported/unsupported gold"
                                    if oracle in {"acceptance-only", "joint"}
                                    else "Unmatched accepted predictions preserved",
                                    cache_sha256=header["array_sha256"],
                                )
                            )
        if index % 8 == 0:
            print(json.dumps(dict(documents=index + 1)), flush=True)
    save(
        output / "results.json",
        dict(
            records=records,
            summary=aggregate(records, "arm", ["relation"]),
            forwards=0,
            split=split,
            interpretation="Conditional ranking before budget and emitted native F1 after budget are distinct. At-most-two uses the same 256 total slots for both models; earlier pairs can consume two slots. Scope/support remain unknown.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.split, a.output)
