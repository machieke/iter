"""Explain cached versus full integrated relation counts without changing controls."""

import json
from pathlib import Path
import numpy as np
from perception.atomspace import AtomSpace
from perception.registration_lattice import RegistrationLattice
from perception.context_relations import RelationScorer, features
from .cycle15_relations import ranked
from .cycle15_common import OLD, cohort, message
from .cycle14_relations import load_cache, predicted_set
from .cycle14_runtime import RUNTIME
from .cycle10_relations import targets
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _, mapping = load_cache("regression")
    files = {}
    for folder in OLD.glob("components-regression*"):
        for file in (folder / "records").glob("*.json"):
            record = json.loads(file.read_text())
            files[(record["id"], record["arm"])] = (file, record)
    models = {
        "reference": RelationScorer.load(".semantic/cycle-13/relation-fits/linear.npz"),
        "relation-only": RelationScorer.load(OLD / "relation-fits/evidence-100-0.npz"),
    }
    ex = RegistrationLattice("high-recall", 512)
    records = []
    for index, row in enumerate(cohort("regression", dataset="component")):
        path = mapping[row["id"]]
        header = json.loads(path.read_text())
        spec = header["specs"]["global"]
        doc = ex.parse(message(row))
        assert sha(path.with_suffix(".npz")) == header["array_sha256"]
        with np.load(path.with_suffix(".npz")) as z:
            vectors = {r["id"]: v for r, v in zip(header["rows"], z["bge"])}
        enriched = [
            dict(
                r,
                dependency=doc[r["head"]].dep_
                if r.get("head") is not None
                else "UNKNOWN",
            )
            for r in spec["rows"]
        ]
        old_x = features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
        new_x = features(enriched, spec["pairs"], spec["lookup"], vectors)
        labels, clusters, gold = targets(spec, row["labels"])
        strict = [
            c if len(r["components"]) == 1 else set()
            for r, c in zip(spec["rows"], clusters)
        ]
        for arm, model in models.items():
            file, original = files[(row["id"], arm)]
            store = file.parent.parent / "stores" / file.stem
            old = ranked(model, old_x, arm == "relation-only")
            new = ranked(model, new_x, arm == "relation-only")

            def emitted(values):
                return [
                    v[:1]
                    if arm == "reference"
                    else [x for x in v if x[1] > 0] or [("UNKNOWN", 0.0)]
                    for v in values
                ]

            before, after = emitted(old), emitted(new)
            with AtomSpace(store, RUNTIME) as space:
                props = space.atoms("Proposal")
                native = {}
                for p in props:
                    if p[2] != "PREDICATE_ALTERNATIVES":
                        continue
                    expr = p[4][0]
                    label = expr[1].removeprefix("predicate:wd:")
                    if label == "predicate:UNKNOWN":
                        label = "UNKNOWN"
                    native[(expr[2][2], expr[3][2], label)] = p[4][1]
                native_pairs = {
                    tuple(p[4][1:3]) for p in props if p[2] == "DOCUMENT_RELATION"
                }
            plan = {
                (spec["rows"][i]["id"], spec["rows"][j]["id"]) for i, j in spec["pairs"]
            }
            predicted = {
                (spec["rows"][i]["id"], spec["rows"][j]["id"], label): score
                for (i, j), values in zip(spec["pairs"], after)
                for label, score in values
            }
            common = set(predicted) & set(native)
            drift = max((abs(predicted[k] - native[k]) for k in common), default=0)
            byid = {r["id"]: i for i, r in enumerate(spec["rows"])}
            actual = predicted_set(
                spec["rows"],
                strict,
                [
                    ((byid[a], byid[b]), [(label, score)])
                    for (a, b, label), score in native.items()
                ],
            )
            historical_projection = predicted_set(
                spec["rows"], clusters, list(zip(spec["pairs"], before))
            )
            corrected = predicted_set(
                spec["rows"], strict, list(zip(spec["pairs"], after))
            )
            native_metric = prf(actual, gold)
            assert native_metric == original["relation"]
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    pairs_equal=native_pairs == plan,
                    native_slots=len(native),
                    cached_slots=sum(len(v) for v in before),
                    enriched_slots=len(predicted),
                    cached_metric=prf(historical_projection, gold),
                    native_metric=native_metric,
                    enriched_metric=prf(corrected, gold),
                    native_reproduced_labels=set(predicted) == set(native),
                    score_max_abs=drift,
                    label_changes=sum(
                        {label for label, _ in a} != {label for label, _ in b}
                        for a, b in zip(before, after)
                    ),
                    cached_rows_missing_dependency=sum(
                        "dependency" not in r for r in spec["rows"]
                    ),
                    changed_feature_columns=np.flatnonzero(
                        np.any(old_x != new_x, axis=0)
                    ).tolist(),
                    discontinuous_endpoint_projection_changes=sum(
                        a != b for a, b in zip(clusters, strict)
                    ),
                    original_record_sha256=sha(file),
                )
            )
        if index % 6 == 0:
            print(json.dumps(dict(documents=index + 1)), flush=True)
    save(
        output / "results.json",
        dict(
            records=records,
            summary=dict(
                records=len(records),
                pairs_equal=all(r["pairs_equal"] for r in records),
                exact_labels=all(r["native_reproduced_labels"] for r in records),
                max_abs=max(r["score_max_abs"] for r in records),
            ),
            forwards=0,
            explanation="Cached global endpoint rows omit dependency flags; integrated PredicateEvidence/EvidencePredicate populate them before feature construction. Native projection also requires a single exact component. Both differences are quantified, never silently excluded. Historical output budgets remain historical; C15 matched-budget diagnostics are separate.",
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    run(p.parse_args().output)
