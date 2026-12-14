"""Development-only stage substitutions and explicit native projection-loss ledgers."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.atomspace import AtomSpace, identity, variable as V
from perception.atom_pipeline import seed_atoms
from perception.composition import RoleLattice
from perception.scheduling import Budget
from perception.context_relations import RelationScorer, features
from perception.relation_evidence import predict
from .cycle14_common import cohort, message, ROOT
from .cycle14_runtime import RUNTIME
from .cycle14_relations import load_cache, predicted_set
from .cycle10_relations import targets
from .cycle11_evaluate import (
    RoleOracleLattice,
    RoleOraclePipeline,
    role_readback,
    aggregate,
)
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle8_corpus import sha


def gold_sets(gold):
    gt = {tuple(e["trigger"]) for e in gold["events"]}
    ga = {
        (tuple(e["trigger"]), tuple(a["head"]))
        for e in gold["events"]
        for a in e["arguments"]
    }
    gl = {
        (tuple(e["trigger"]), tuple(a["head"]), a["role"])
        for e in gold["events"]
        for a in e["arguments"]
    }
    gg = {
        (
            tuple(e["trigger"]),
            tuple(sorted((tuple(a["head"]), a["role"]) for a in e["arguments"])),
        )
        for e in gold["events"]
    }
    return gt, ga, gl, gg


def serialize(space, msg, gold):
    """Gold heads/roles as actual contextual propositions in an isolated oracle space."""
    atoms = [
        [
            "Message",
            msg.message_id,
            msg.conversation_id,
            msg.source_id,
            msg.timestamp,
            msg.content,
            0,
        ]
    ]
    for number, frame in enumerate(gold["events"]):
        trigger = frame["trigger"]
        own = identity("gold-occ", msg.message_id, trigger)
        event = identity("gold-event", msg.message_id, number)
        atoms += [
            [
                "Occurrence",
                own,
                msg.message_id,
                [trigger],
                msg.content[slice(*trigger)],
                ["PREDICATE_TRIGGER"],
            ],
            ["Event", event, msg.message_id, "predicate:annotation-frame"],
        ]
        args = [["Arg", "event", event]]
        for a in frame["arguments"]:
            h = a["head"]
            oid = identity("gold-occ", msg.message_id, h)
            ref = identity("gold-ref", oid)
            atoms += [
                [
                    "Occurrence",
                    oid,
                    msg.message_id,
                    [h],
                    msg.content[slice(*h)],
                    ["ARGUMENT_HEAD"],
                ],
                ["Referent", ref, msg.conversation_id, "ANNOTATED_HEAD", "UNKNOWN"],
                ["Reference", oid, ref, "ORACLE_HEAD", msg.message_id],
            ]
            args.append(["Arg", "external:" + a["role"], ref])
        grouped = {}
        for _, name, value in args:
            grouped.setdefault(name, []).append(value)
        expr = [
            "Relation",
            "predicate:annotation-frame",
            *[
                [
                    "Arg",
                    name,
                    values[0] if len(values) == 1 else ["Participants", *values],
                ]
                for name, values in sorted(grouped.items())
            ],
        ]
        prop, aid, eid = [
            identity(k, event) for k in ["gold-prop", "gold-assertion", "gold-evidence"]
        ]
        atoms += [
            ["Proposition", prop, msg.message_id, expr],
            [
                "Assertion",
                aid,
                msg.message_id,
                prop,
                "annotation:oracle",
                "UNKNOWN",
                "UNKNOWN",
                "UNKNOWN",
                "UNKNOWN",
                "UNKNOWN",
            ],
            ["Evidence", eid, msg.message_id, own],
            [
                "Support",
                eid,
                aid,
                msg.message_id,
                "annotation:oracle",
                "ANNOTATION_ORACLE_ONLY",
            ],
            ["Active", eid],
        ]
    merged = {}
    others = []
    for atom in atoms:
        if atom[0] == "Occurrence":
            if atom[1] in merged:
                merged[atom[1]][5] = sorted(set(merged[atom[1]][5] + atom[5]))
            else:
                merged[atom[1]] = atom
        else:
            others.append(atom)
    space.apply(
        identity("gold-serialization", msg.message_id), [*others, *merged.values()]
    )


def roles(output):
    output.mkdir(parents=True, exist_ok=False)
    base = RoleLattice("role", 64)
    records = []
    for index, row in enumerate(cohort("development", dataset="role")):
        msg = message(row)
        doc = base.parse(msg)
        expected = gold_sets(row["labels"])
        for mode in [
            "gold-triggers",
            "gold-spans",
            "gold-labels",
            "gold-all",
            "serialized-gold",
        ]:
            with AtomSpace(output / "stores" / f"{index}-{mode}", RUNTIME) as space:
                if mode == "serialized-gold":
                    serialize(space, msg, row["labels"])
                else:
                    space.apply("seed", seed_atoms())
                    ex = RoleOracleLattice(base, row["labels"], mode)
                    pipeline = RoleOraclePipeline(
                        space, ex, gold=row["labels"], oracle_mode=mode
                    )
                    pipeline.run(msg, Budget(120, 3), 2)
                actual = role_readback(space, msg, doc)
                names = ["trigger", "argument", "role", "grouping"]
                records.append(
                    dict(
                        id=row["id"],
                        source=row["source"],
                        arm=mode,
                        **{k: prf(p, g) for k, p, g in zip(names, actual, expected)},
                        loss_ledger={
                            k: sorted(g - p) for k, p, g in zip(names, actual, expected)
                        },
                        extra_predictions={
                            k: sorted(p - g) for k, p, g in zip(names, actual, expected)
                        },
                        unsupported_head_spans=[
                            a["head"]
                            for e in row["labels"]["events"]
                            for a in e["arguments"]
                            if not any(
                                [t.idx, t.idx + len(t.text)] == a["head"] for t in doc
                            )
                        ],
                    )
                )
        if index % 8 == 0:
            print(json.dumps(dict(role_oracle_documents=index + 1)), flush=True)
    save(
        output / "results.json",
        dict(
            records=records,
            summary=aggregate(
                records, "arm", ["trigger", "argument", "role", "grouping"]
            ),
            scope="Development diagnostics only. Historical bounded oracle composer is a separate intervention, not the integrated automatic treatment. Gold-triggers changes trigger population; gold-spans changes trigger and argument admission; gold-labels changes labeling in the oracle frame domain; gold-all combines them. Direct native serialization isolates representation/readback loss. All losses retained.",
        ),
    )


def endpoints(output):
    output.mkdir(parents=True, exist_ok=False)
    fits = json.loads((ROOT / "relation-fits/fits.json").read_text())["fits"]
    name = json.loads(
        Path("docs/semantic-perception/cycle-14-relation-development.json").read_text()
    )["model"]
    models = {
        "reference": RelationScorer.load(".semantic/cycle-13/relation-fits/linear.npz")
    }
    for seed in range(3):
        n = name.rsplit("-", 1)[0] + "-" + str(seed)
        models[n] = RelationScorer.load(fits[n]["path"])
    _, mapping = load_cache("development")
    records = []
    for index, row in enumerate(cohort("development")):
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
                for name, model in models.items():
                    values = (
                        [[(label, s)] for label, s in model.predict(x)]
                        if name == "reference"
                        else predict(model, x)
                    )
                    adds = [
                        [
                            "Proposal",
                            identity("endpoint-oracle", row["id"], plan, name, k),
                            "ENDPOINT_ORACLE",
                            row["id"],
                            [plan, name, i, j, [[label, s] for label, s in value]],
                            "UNVERIFIED_NOT_SUPPORT",
                        ]
                        for k, ((i, j), value) in enumerate(zip(spec["pairs"], values))
                    ]
                    space.apply(identity("endpoint-cell", row["id"], plan, name), adds)
                    native = space.query(
                        [
                            "Proposal",
                            V("p"),
                            "ENDPOINT_ORACLE",
                            row["id"],
                            [plan, name, V("i"), V("j"), V("v")],
                            "UNVERIFIED_NOT_SUPPORT",
                        ],
                        [V("i"), V("j"), V("v")],
                        4096,
                    )
                    pred = predicted_set(
                        spec["rows"], clusters, [((i, j), v) for i, j, v in native]
                    )
                    records.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            plan=plan,
                            model=name,
                            relation=prf(pred, gold),
                            candidate_pairs=len(spec["pairs"]),
                            conditional_positive_correct=sum(
                                bool(set(t) & {label for label, _ in v})
                                for t, v in zip(labels, values)
                            ),
                            conditional_top1_correct=sum(
                                bool(t) and v[0][0] in t for t, v in zip(labels, values)
                            ),
                            conditional_positive_pairs=sum(bool(t) for t in labels),
                            predicted_slots=sum(len(v) for v in values),
                        )
                    )
    save(
        output / "results.json",
        dict(
            records=records,
            forwards=0,
            scope="Gold endpoints are a distinct population intervention using frozen gold endpoint plan; automatic predicates retained. Global cells are seed stability on identical cached features and native readback; seeds 1/2 never select the primary.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["roles", "endpoints"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    (roles if a.kind == "roles" else endpoints)(Path(a.output))
