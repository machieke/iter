"""Post-freeze native error counts on development/exposed regression only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from perception.atomspace import AtomSpace, variable as V
from perception.registration_lattice import ENTITY
from .cycle14_common import ROOT, cohort
from .cycle14_relations import load_cache, predicted_set
from .cycle14_runtime import RUNTIME
from .cycle10_relations import targets
from .cycle9_evaluate import prf
from .cycle4_corpus import save


def run(output, reuse_relations=None):
    result = dict(
        relations=json.loads(Path(reuse_relations).read_text())["relations"]
        if reuse_relations
        else [],
        role_admission=[],
    )
    selected = json.loads(
        Path("docs/semantic-perception/cycle-14-selection.json").read_text()
    )["relation"]["model"]
    for split, directory in [
        ("development", "relation-development"),
        ("regression", "relations-regression"),
    ]:
        if reuse_relations:
            continue
        _, mapping = load_cache(split)
        original = json.loads((ROOT / directory / "results.json").read_text())
        recorded = {(r["id"], r["arm"]): r for r in original["records"]}
        for index, row in enumerate(cohort(split)):
            spec = json.loads(mapping[row["id"]].read_text())["specs"]["global"]
            _, clusters, gold = targets(spec, row["labels"], False)
            byid = {r["id"]: i for i, r in enumerate(spec["rows"])}
            gold_pairs = defaultdict(set)
            for a, label, b in gold:
                gold_pairs[(a, b)].add(label)
            with AtomSpace(ROOT / directory / "stores" / str(index), RUNTIME) as space:
                for model in ["reference", selected]:
                    arm = model + "/automatic"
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
                    projected = [
                        ((byid[a], byid[b]), values) for a, b, values in native
                    ]
                    predicted = predicted_set(spec["rows"], clusters, projected)
                    assert (
                        prf(predicted, gold) == recorded[(row["id"], arm)]["relation"]
                    )
                    pred_pairs = defaultdict(set)
                    for a, label, b in predicted:
                        pred_pairs[(a, b)].add(label)
                    result["relations"].append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            split=split,
                            arm=arm,
                            predicted_triples=len(predicted),
                            gold_triples=len(gold),
                            true_positive_triples=len(predicted & gold),
                            missed_gold_triples=len(gold - predicted),
                            unannotated_predicted_triples=len(predicted - gold),
                            wrong_predicate_on_annotated_ordered_pair=sum(
                                (a, b) in gold_pairs for a, _, b in predicted - gold
                            ),
                            reversed_annotated_triples=sum(
                                (b, label, a) in gold
                                for a, label, b in predicted - gold
                            ),
                            predictions_on_unannotated_ordered_pairs=sum(
                                (a, b) not in gold_pairs for a, _, b in predicted
                            ),
                            annotated_multilabel_pairs=sum(
                                len(v) > 1 for v in gold_pairs.values()
                            ),
                            complete_multilabel_hits=sum(
                                len(v) > 1 and v <= pred_pairs[p]
                                for p, v in gold_pairs.items()
                            ),
                            predicted_multilabel_pairs=sum(
                                len(v) > 1 for v in pred_pairs.values()
                            ),
                            abstention_slots=sum(
                                label == "UNKNOWN"
                                for _, values in projected
                                for label, _ in values
                            ),
                            support_assertions=0,
                        )
                    )
    for index, row in enumerate(cohort("development", dataset="role")):
        with AtomSpace(
            ROOT / "role-development/stores" / f"{index}-reference", RUNTIME
        ) as space:
            occurrences = space.atoms("Occurrence")
            proposals = space.atoms("Proposal")
            metadata = {a[3]: a[4] for a in proposals if a[2] == "REGISTRATION"}
            assert all(isinstance(v[2], list) for v in metadata.values())
            active = {a[1] for a in space.atoms("Active")}
            snapshots = [
                a for a in proposals if a[2] == "SELECTION_SNAPSHOT" and a[1] in active
            ]
            assert len(snapshots) == 1
            selected = {c[0] for c in snapshots[0][4][-1] if c[1] == "SELECTED"}
            local = [a for a in proposals if a[2] == "ROLE_LOCAL_SELECTION"]
            assert len(local) <= 1
            role_selected = {
                c[0] for c in (local[0][4][1] if local else []) if c[1] == "SELECTED"
            }
            activated = {a[3] for a in proposals if a[2] == "ROLE_ACTIVATION"}
            kinds = defaultdict(Counter)
            for a in occurrences:
                for kind in metadata[a[1]][2]:
                    kinds[kind]["registered"] += 1
                    kinds[kind]["global_selected"] += a[1] in selected
                    kinds[kind]["role_selected"] += a[1] in role_selected
                    kinds[kind]["role_activated"] += a[1] in activated
            heads = {
                tuple(a["head"])
                for e in row["labels"]["events"]
                for a in e["arguments"]
            }
            details = []
            for head in sorted(heads):
                matches = [a for a in occurrences if a[3] == [list(head)]]
                details.append(
                    dict(
                        head=head,
                        registered=bool(matches),
                        global_selected=any(a[1] in selected for a in matches),
                        role_selected=any(a[1] in role_selected for a in matches),
                        role_activated=any(a[1] in activated for a in matches),
                        kinds=sorted({k for a in matches for k in metadata[a[1]][2]}),
                    )
                )
            result["role_admission"].append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    kinds=dict(kinds),
                    gold_heads=details,
                    role_local_available=bool(local),
                )
            )
    result["scope"] = (
        "Post-freeze diagnostic from actual native journals; no altered predictions. Relation errors are annotation-relative, not verified unsupported claims; direction categories overlap. Role type counts are source occurrences, gold_heads deduplicate across events. Selection is attention, never truth. Training and final scores unchanged."
    )
    save(Path(output), result)


def component_types(output):
    records = []
    for index, row in enumerate(cohort("regression")):
        directory = (
            "components-regression"
            if index < 9
            else f"components-regression-shard-{index // 9}"
        )
        local_index = index % 9
        record = json.loads(
            (ROOT / directory / "records" / f"{local_index}-reference.json").read_text()
        )
        assert record["id"] == row["id"]
        selected = set(record["selection_ids"])
        with AtomSpace(
            ROOT / directory / "stores" / f"{local_index}-reference", RUNTIME
        ) as space:
            occurrences = space.atoms("Occurrence")
            kinds = {
                a[3]: set(a[4][2])
                for a in space.atoms("Proposal")
                if a[2] == "REGISTRATION"
            }
            registered = {tuple(a[3][0]) for a in occurrences if len(a[3]) == 1}
            entity_registered = {
                tuple(a[3][0])
                for a in occurrences
                if len(a[3]) == 1 and kinds.get(a[1], set()) & ENTITY
            }
            chosen = {
                tuple(a[3][0])
                for a in occurrences
                if len(a[3]) == 1 and a[1] in selected
            }
            by_type = defaultdict(set)
            for cluster in row["labels"]["clusters"]:
                for mention in cluster["mentions"]:
                    by_type[mention["type"]].add((mention["start"], mention["end"]))
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    types={
                        typ: dict(
                            gold=len(spans),
                            registered=len(spans & registered),
                            selected=len(spans & chosen),
                            entity_registered=len(spans & entity_registered),
                            entity_selected=len(spans & chosen & entity_registered),
                        )
                        for typ, spans in by_type.items()
                    },
                )
            )
    save(
        Path(output),
        dict(
            records=records,
            scope="Post-freeze exposed-regression type audit; exact gold spans and native registered/selected IDs. Measures attention suppression, not truth. No retuning.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reuse-relations")
    parser.add_argument("--component-types", action="store_true")
    args = parser.parse_args()
    if args.component_types:
        component_types(args.output)
    else:
        run(args.output, args.reuse_relations)
