"""Corrected control readback, exact gold serialization and argument loss ledger."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from perception.atomspace import AtomSpace, canonical, identity
from perception.native_answers import answers, role_readback
from perception.role_evidence import RoleScorer, features
from perception.role_decisions import candidates
from perception.registration_lattice import RegistrationLattice, ENTITY
from perception.composition import event_frames
from .cycle11_evaluate import role_readback as legacy_readback, aggregate
from .cycle14_oracles import gold_sets, serialize
from .cycle14_runtime import RUNTIME
from .cycle15_common import ROOT, OLD, cohort, message
from .cycle4_corpus import save
from .cycle9_evaluate import prf

NAMES = ["trigger", "argument", "role", "grouping"]


def serialize15(space, msg, gold):
    serialize(space, msg, gold)
    # Explicit migration of the legacy generic-predicate oracle: retain the
    # frame-specific annotation as a versioned native field, separate from truth.
    space.apply(
        identity("gold-frame-contract-v15", msg.message_id),
        [
            [
                "Proposal",
                identity("gold-frame-v15", msg.message_id, i),
                "ANNOTATED_FRAME_V15",
                msg.message_id,
                [
                    identity("gold-event", msg.message_id, i),
                    event.get("roleset", "UNKNOWN"),
                    event["trigger"],
                ],
                "ANNOTATION_ORACLE_ONLY",
            ]
            for i, event in enumerate(gold["events"])
        ],
    )


def ledger(row, doc, registered, model, vectors, actual):
    frames, _ = event_frames(doc)
    triggers = {f["trigger"] for f in frames}
    tokens = {(t.idx, t.idx + len(t.text)): t.i for t in doc}
    decisions = {}
    for trigger in triggers:
        heads = candidates(doc, registered, trigger, "entity")
        pred = model.predict(
            features(doc, [(trigger, h) for h in heads], vectors, True)
        )
        kept = sorted(zip(heads, pred), key=lambda x: (-x[1][1], x[0]))
        selected = {h for h, p in kept if p[1] > 0}
        selected = set([h for h, p in kept if p[1] > 0][:8])
        decisions[trigger] = (heads, dict(zip(heads, pred)), selected)
    records = []
    for event in row["labels"]["events"]:
        trigger = tuple(event["trigger"])
        ti = tokens.get(trigger)
        role_counts = Counter(a["role"] for a in event["arguments"])
        for argument in event["arguments"]:
            head = tuple(argument["head"])
            hi = tokens.get(head)
            occurrences = [r for r in registered if r["components"] == [list(head)]]
            head_rows = [
                r for r in registered if hi is not None and r.get("head") == hi
            ]
            kind = any(set(r["kinds"]) & ENTITY for r in head_rows)
            same = (
                ti is not None
                and hi is not None
                and doc[ti].sent.start == doc[hi].sent.start
            )
            old = candidates(doc, registered, ti, "entity") if ti is not None else []
            broad = (
                candidates(doc, registered, ti, "registered") if ti is not None else []
            )
            predicted, kept = decisions.get(ti, ([], {}, set()))[1:]
            prediction = predicted.get(hi)
            stages = dict(
                trigger=ti in triggers,
                occurrence=bool(occurrences),
                head_mapping=hi is not None,
                kind=kind,
                sentence=same,
                candidate_cap=hi in old,
                attachment=prediction is not None and prediction[1] > 0,
                output_cap=hi in kept,
                composition_cap=True,
                label=prediction is not None and prediction[0] == argument["role"],
                native_activation=(trigger, head) in actual[1],
                native_role=(trigger, head, argument["role"]) in actual[2],
                grouping=any(
                    t == trigger
                    and tuple(
                        sorted(
                            (tuple(a["head"]), a["role"]) for a in event["arguments"]
                        )
                    )
                    == args
                    for t, args in actual[3]
                ),
            )
            failed = [k for k, v in stages.items() if not v]
            records.append(
                dict(
                    trigger=trigger,
                    head=head,
                    role=argument["role"],
                    occurrence_ids=[r["id"] for r in occurrences],
                    eligible_head_ids=[r["id"] for r in head_rows],
                    stages=stages,
                    first_failure=failed[0] if failed else None,
                    overlapping_reasons=failed,
                    attachment_score=prediction[1] if prediction else None,
                    threshold=0,
                    role_alternatives=[prediction[0]] if prediction else [],
                    entity_rank=old.index(hi) + 1 if hi in old else None,
                    broad_rank=broad.index(hi) + 1 if hi in broad else None,
                    usable_entity=ti in triggers and hi in old,
                    usable_broad=ti in triggers and hi in broad,
                    strata=dict(
                        pos=doc[hi].pos_ if hi is not None else "UNMAPPED",
                        role=argument["role"],
                        repeated_role=role_counts[argument["role"]] > 1,
                        sentence_distance=(
                            sum(1 for _ in doc[:hi].sents)
                            - sum(1 for _ in doc[:ti].sents)
                        )
                        if hi is not None and ti is not None
                        else None,
                        nested_span=any(
                            len(r["components"]) > 1 or r["components"] != [list(head)]
                            for r in head_rows
                        ),
                        unresolved=not stages["native_activation"],
                    ),
                    composition_bound=dict(
                        cap=16,
                        scope="current compose trigger/view",
                        maximum_entering_learned_path=8,
                        causal=False,
                    ),
                )
            )
    return records


def run(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    model = RoleScorer.load(OLD / "role-fits/context-10-0.npz")
    results = []
    ledgers = []
    gold_results = []
    for index, row in enumerate(cohort(split)):
        msg = message(row)
        doc, registered, _, _ = ex.extract(msg)
        expected = gold_sets(row["labels"])
        for arm in ["reference", "context-10-0/independent"]:
            base = OLD / (
                "role-development" if split == "development" else "roles-final"
            )
            store = base / "stores" / f"{index}-{arm.replace('/', '-')}"
            if split != "development":
                subset = json.loads(
                    (OLD / "roles-final-recovery/execution-subset.json").read_text()
                )
                if index >= subset["start"]:
                    local = index - subset["start"]
                    assert subset["sources"][local] == row["id"]
                    store = (
                        OLD
                        / "roles-final-recovery/stores"
                        / f"{local}-{arm.replace('/', '-')}"
                    )
            if not store.exists():
                raise FileNotFoundError(store)
            with AtomSpace(store, RUNTIME) as space:
                before = canonical(space.atoms())
                actual = role_readback(space, msg, doc)
                legacy = legacy_readback(space, msg, doc)
                after = canonical(space.atoms())
                assert before == after
                results.append(
                    dict(
                        id=row["id"],
                        source=row["source"],
                        arm=arm,
                        **{k: prf(p, g) for k, p, g in zip(NAMES, actual, expected)},
                        legacy={
                            k: prf(p, g) for k, p, g in zip(NAMES, legacy, expected)
                        },
                        native_unchanged=True,
                    )
                )
                if arm != "reference":
                    cache = OLD / "role-development-encoding" / f"{index}.npz"
                    if split != "development":
                        cache = ROOT / "role-regression15-encoding" / f"{index}.npz"
                    with np.load(cache) as data:
                        vectors = data["tokens"]
                    items = ledger(row, doc, registered, model, vectors, actual)
                    ledgers.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            records=items,
                            unique_heads=len({tuple(v["head"]) for v in items}),
                            attachments=len(
                                {(tuple(v["trigger"]), tuple(v["head"])) for v in items}
                            ),
                            triples=len(items),
                        )
                    )
        with AtomSpace(output / "gold" / str(index), RUNTIME) as space:
            serialize15(space, msg, row["labels"])
            actual = role_readback(space, msg, doc)
            full = answers(space, msg.conversation_id)
            projection_losses = [
                dict(event=i, head=a["head"], field="UP head/parser token")
                for i, e in enumerate(row["labels"]["events"])
                for a in e["arguments"]
                if not any([t.idx, t.idx + len(t.text)] == a["head"] for t in doc)
            ]
            wanted_events = {
                identity("gold-event", msg.message_id, i)
                for i in range(len(row["labels"]["events"]))
            }
            exact = (
                actual == expected
                and {a["event"] for a in full["answers"]} == wanted_events
            )
            by_event = {a["event"]: a for a in full["answers"]}
            field_fidelity = []
            for i, event in enumerate(row["labels"]["events"]):
                answer = by_event.get(identity("gold-event", msg.message_id, i), {})
                wanted = sorted(
                    ("external:" + a["role"], tuple(a["head"]))
                    for a in event["arguments"]
                )
                got = sorted(
                    (b["role"], tuple(o["components"][0]))
                    for b in answer.get("bindings", [])
                    for o in b["occurrences"]
                )
                field_fidelity.append(
                    bool(answer)
                    and wanted == got
                    and answer.get("annotated_roleset")
                    == event.get("roleset", "UNKNOWN")
                    and bool(answer.get("active_evidence"))
                    and answer.get("evidence_occurrence", [None, None, None, None])[3]
                    == [event["trigger"]]
                    and all(
                        answer.get(k) == "UNKNOWN"
                        for k in [
                            "polarity",
                            "modality",
                            "time",
                            "attribution",
                            "quotation",
                        ]
                    )
                )
            gold_results.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    exact=exact,
                    structured_fields_exact=all(field_fidelity),
                    frame_field_checks=field_fidelity,
                    metrics={k: prf(p, g) for k, p, g in zip(NAMES, actual, expected)},
                    projection_losses=projection_losses,
                    unsupported_annotation_fields=[
                        "original full argument span (not annotated)",
                    ],
                    scope_mask="UP scope unannotated; literal UNKNOWN retained, not scored as supported scope",
                )
            )
        if index % 8 == 0:
            print(json.dumps(dict(documents=index + 1)), flush=True)
    save(
        output / "controls.json",
        dict(records=results, summary=aggregate(results, "arm", NAMES)),
    )
    save(
        output / "ledger.json",
        dict(
            records=ledgers,
            first_failures=dict(
                Counter(v["first_failure"] for r in ledgers for v in r["records"])
            ),
            overlaps=dict(
                Counter(
                    k
                    for r in ledgers
                    for v in r["records"]
                    for k in v["overlapping_reasons"]
                )
            ),
        ),
    )
    save(
        output / "gold.json",
        dict(
            records=gold_results,
            exact=sum(r["exact"] for r in gold_results),
            documents=len(gold_results),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="development")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.split, a.output)
