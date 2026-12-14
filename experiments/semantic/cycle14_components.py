"""Complete integrated native component readback on development/exposed regression."""

import argparse
import copy
import json
import time
from pathlib import Path
from collections import defaultdict
from perception.atomspace import AtomSpace
from perception.atom_pipeline import seed_atoms
from perception.registration_lattice import ENTITY, RegistrationLattice
from perception.lazy_encoder import LazyContextEncoder
from perception.integrated_profile import build_pipeline, publish_profile
from perception.scheduling import Budget
from .cycle14_runtime import configuration, REPO, ROOT, RUNTIME
from .cycle14_common import cohort, message
from .cycle13_registration import spans, gold_spans, metrics
from .cycle13_identity import evaluate as identity_metrics
from .cycle9_evaluate import prf, sets
from .cycle4_corpus import save


def profiles(output, role_model=None):
    template = json.loads(
        (
            REPO / "docs/semantic-perception/cycle-14-integrated-reference.json"
        ).read_text()
    )
    for value in template["artifacts"].values():
        value["path"] = str(
            (REPO / "docs/semantic-perception" / value["path"]).resolve()
        )
    role = json.loads((ROOT / "role-fits/fits.json").read_text())["fits"]
    if role_model is None:
        decision = json.loads(
            (
                REPO / "docs/semantic-perception/cycle-14-role-development.json"
            ).read_text()
        )
        role_model = decision["model"]
        assignment = decision["assignment"]
    else:
        assignment = "independent"
    relation = json.loads(
        (
            REPO / "docs/semantic-perception/cycle-14-relation-development.json"
        ).read_text()
    )["model"]
    rf = json.loads((ROOT / "relation-fits/fits.json").read_text())["fits"][relation]
    values = {
        "reference": template,
        "role-only": copy.deepcopy(template),
        "relation-only": copy.deepcopy(template),
    }
    values["role-only"]["name"] = "cycle14-role-" + role_model + "-" + assignment
    values["role-only"]["role_local"].update(
        scorer="contextual" if role[role_model]["contextual"] else "syntax",
        assignment=assignment,
    )
    values["role-only"]["artifacts"]["role"] = dict(
        path=str(Path(role[role_model]["path"]).resolve()),
        sha256=role[role_model]["sha256"],
    )
    values["relation-only"]["name"] = "cycle14-relation-" + relation
    values["relation-only"]["artifacts"]["relation_evidence"] = dict(
        path=str(Path(rf["path"]).resolve()), sha256=rf["sha256"]
    )
    paths = {}
    for name, value in values.items():
        p = output / "profiles" / f"{name}.json"
        save(p, value)
        paths[name] = p.resolve()
    return paths


def run(split, output, limit=None, role_model=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "profiles").mkdir()
    (output / "records").mkdir()
    paths = profiles(output, role_model)
    encoder = LazyContextEncoder(
        ".semantic/cycle-4/models/1", ROOT / "component-views", ROOT, verification=True
    )
    ex = RegistrationLattice("high-recall", 512)
    data = cohort(split)
    data = data[:limit] if limit else data
    records = []
    for index, row in enumerate(data):
        msg = message(row)
        gold = gold_spans(row, "component")
        _, lookup, _, relations = sets(row["labels"])
        for arm, path in paths.items():
            began = time.monotonic()
            before = encoder.forward_calls
            failure = None
            with AtomSpace(output / "stores" / f"{index}-{arm}", RUNTIME) as space:
                p, profile = build_pipeline(space, configuration(output, profile=path))
                p.encoder = encoder
                p.extractor = ex
                publish_profile(space, profile)
                space.apply("contextual-seeds-v1", seed_atoms())
                try:
                    p.run(msg, Budget(240, 20000))
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                rows = p.rows(msg.message_id)
                by = {r["id"]: r for r in rows}
                _, choices = p.selection(msg.message_id)
                chosen = {c[0] for c in choices if c[1] == "SELECTED"}
                props = space.atoms("Proposal")
                bindings = {}
                ranks = defaultdict(list)
                for a in props:
                    if a[2] == "IDENTITY_BINDING":
                        bindings[a[3]] = None if a[4][1] == "UNRESOLVED" else a[4][1]
                for a in space.atoms("Hypothesis"):
                    if a[5] == "TENTATIVE_NOT_SUPPORT":
                        ranks[a[2]].append([a[3], a[4]])
                for key in ranks:
                    ranks[key].sort(key=lambda a: (-a[1], a[0]))
                im = identity_metrics(
                    [r for r in rows if set(r["kinds"]) & ENTITY],
                    bindings,
                    ranks,
                    row["labels"],
                )
                pairs = [tuple(a[4][1:3]) for a in props if a[2] == "DOCUMENT_RELATION"]
                owners = {
                    oid: lookup.get(tuple(r["components"][0]), set())
                    if len(r["components"]) == 1
                    else set()
                    for oid, r in by.items()
                }
                covered = {
                    (a, label, b)
                    for left, right in pairs
                    for a in owners[left]
                    for b in owners[right]
                    for label in {x[1] for x in relations}
                    if (a, label, b) in relations
                }
                predicted = set()
                pair_labels = defaultdict(set)
                for a in props:
                    if a[2] != "PREDICATE_ALTERNATIVES":
                        continue
                    expr = a[4][0]
                    label = expr[1].removeprefix("predicate:wd:")
                    left, right = expr[2][2], expr[3][2]
                    pair_labels[(left, right)].add(label)
                    ls = owners.get(left, set()) or {"missing:" + left}
                    rs = owners.get(right, set()) or {"missing:" + right}
                    predicted.update((x, label, y) for x in ls for y in rs)
                eligible = correct = 0
                for left, right in pairs:
                    truth = {
                        label
                        for x, label, y in relations
                        if x in owners[left] and y in owners[right]
                    }
                    eligible += bool(truth)
                    correct += bool(truth & pair_labels[(left, right)])
                record = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    profile_id=profile["id"],
                    mention=metrics(
                        spans([r for r in rows if r["id"] in chosen], "component"), gold
                    ),
                    registered=metrics(spans(rows, "component"), gold),
                    identity=im,
                    relation=prf(predicted, relations),
                    candidate_recall=len(covered) / max(1, len(relations)),
                    candidate_pairs=len(pairs),
                    conditional_positive_correct=correct,
                    conditional_positive_pairs=eligible,
                    predicate_slots=sum(len(x) for x in pair_labels.values()),
                    failure=failure,
                    pending=len(p.work(msg.message_id)),
                    seconds=time.monotonic() - began,
                    new_forwards=encoder.forward_calls - before,
                    native=space.stats(),
                    selection_ids=sorted(chosen),
                    binding_choices=bindings,
                    ordered_pairs=sorted(pairs),
                )
                records.append(record)
                save(output / "records" / f"{index}-{arm}.json", record)
        print(
            json.dumps(
                dict(completed=index + 1, split=split, forwards=encoder.forward_calls)
            ),
            flush=True,
        )
    save(
        output / "results.json",
        dict(
            records=records,
            split=split,
            forwards=encoder.forward_calls,
            tokens=encoder.tokens,
            scope="Actual complete reconciled integrated profiles. ReDocRED previously exposed final is regression, not fresh confirmation. Failures retained in end-to-end denominators.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "regression"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--role-model")
    a = p.parse_args()
    run(a.split, a.output, a.limit, a.role_model)
