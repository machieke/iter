"""Matched profile execution with complete native readback and preserved failures."""

import argparse
import copy
import json
import time
from pathlib import Path
from perception.atomspace import AtomSpace
from perception.atom_pipeline import seed_atoms
from perception.registration_lattice import RegistrationLattice
from perception.lazy_encoder import LazyContextEncoder
from perception.integrated_profile import build_pipeline, publish_profile
from perception.native_answers import role_readback
from perception.role_decisions import unpack_hypothesis
from perception.scheduling import Budget
from .cycle15_common import ROOT, OLD, PUBLIC, cohort, message
from .cycle14_runtime import configuration, RUNTIME
from .cycle14_oracles import gold_sets
from .cycle11_evaluate import aggregate
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle8_corpus import sha

NAMES = ["trigger", "argument", "role", "grouping"]


def profiles(output, phase):
    template = json.loads((PUBLIC / "cycle-15-baseline-profile.json").read_text())
    for artifact in template["artifacts"].values():
        artifact["path"] = str((PUBLIC / artifact["path"]).resolve())
    fits = json.loads((ROOT / "role-fits/fits.json").read_text())["fits"]
    if phase == "independent":
        names = list(fits)
    elif phase == "joint":
        independent = ROOT / "development-independent-v151/results.json"
        if not independent.exists():
            independent = ROOT / "development-independent/results.json"
        summary = json.loads(independent.read_text())["summary"]
        names = [
            max(
                (n for n in fits if n.startswith(width)),
                key=lambda n: (
                    summary[n + "/independent"]["metrics"]["grouping"]["macro_f1"],
                    summary[n + "/independent"]["metrics"]["role"]["macro_f1"],
                    -summary[n + "/independent"]["seconds"],
                ),
            )
            for width in ["compressed", "full"]
        ]
    elif phase == "final":
        lock = json.loads((PUBLIC / "cycle-15-selection.json").read_text())
        return {lock["selected"]: Path(lock["selected_profile"])}
    else:
        raise ValueError(phase)
    values = {}
    for name in names:
        model = fits[name]
        row = copy.deepcopy(template)
        row["schema_version"] = 3
        row["name"] = "cycle15-" + name + "-" + phase
        row["role_local"].update(
            scorer="full" if model["width"] == "full" else "contextual",
            assignment=phase,
            candidates="registered",
            head_cap=32,
            output_cap=8,
            decision="alternatives",
        )
        row["artifacts"]["role"] = dict(
            path=str(Path(model["path"]).resolve()), sha256=model["sha256"]
        )
        values[name + "/" + phase] = row
    if phase == "independent":
        row = copy.deepcopy(template)
        row["schema_version"] = 3
        row["name"] = "cycle15-admission-only"
        row["role_local"].update(
            scorer="contextual",
            assignment="independent",
            candidates="registered",
            head_cap=32,
            output_cap=8,
            decision="historical",
        )
        path = OLD / "role-fits/context-10-0.npz"
        row["artifacts"]["role"] = dict(path=str(path.resolve()), sha256=sha(path))
        values = {"admission-only": row, **values}
    paths = {}
    for name, row in values.items():
        path = output / "profiles" / (name.replace("/", "-") + ".json")
        save(path, row)
        paths[name] = path
    return paths


def run(phase, output, limit=None, resume_from=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "profiles").mkdir()
    (output / "records").mkdir()
    paths = profiles(output, phase)
    split = "regression15" if phase == "final" else "development"
    data = cohort(split)
    data = data[:limit] if limit else data
    ex = RegistrationLattice("high-recall", 512)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", ROOT / "native-views", ROOT, verification=True
    )
    records = []
    prior = {}
    if resume_from:
        resume_from = Path(resume_from)
        for file in (resume_from / "records").glob("*.json"):
            record = json.loads(file.read_text())
            if not record["failure"] and not record["pending"]:
                prior[(record["id"], record["arm"])] = (record, file)
    for index, row in enumerate(data):
        msg = message(row)
        doc, registered, _, _ = ex.extract(msg)
        gold = gold_sets(row["labels"])
        for arm, path in paths.items():
            if (row["id"], arm) in prior:
                record, file = prior[(row["id"], arm)]
                with AtomSpace(
                    resume_from / "stores" / file.stem, RUNTIME
                ) as old_space:
                    corrected = role_readback(old_space, msg, doc)
                    assert all(
                        record[k] == prf(pred, want)
                        for k, pred, want in zip(NAMES, corrected, gold)
                    ), "Readback changed; invalidate rather than mix estimates"
                record = dict(
                    record,
                    reused_completed_cell=str(file),
                    corrected_reader_reverified=True,
                )
                records.append(record)
                save(output / "records" / file.name, record)
                continue
            started = time.monotonic()
            before = enc.forward_calls
            failure = None
            store = output / "stores" / f"{index}-{arm.replace('/', '-')}"
            with AtomSpace(store, RUNTIME) as space:
                cfg = configuration(output, profile=path.resolve())
                cfg["resource_root"] = str(ROOT.resolve())
                p, profile = build_pipeline(space, cfg)
                p.encoder = enc
                p.extractor = ex
                publish_profile(space, profile)
                space.apply("contextual-seeds-v1", seed_atoms())
                try:
                    p.run(msg, Budget(180, 10000))
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                actual = role_readback(space, msg, doc)
                proposals = space.atoms("Proposal")
                assignments = [
                    unpack_hypothesis(a[4])
                    for a in proposals
                    if a[2] == "ROLE_ASSIGNMENTS_V15"
                ]
                # Exclude only operational timing in diagnostic hypothesis fingerprint.
                state = dict(
                    selected=p.selection(msg.message_id)[1],
                    identity=[
                        a
                        for a in proposals
                        if a[2] in {"IDENTITY_HYPOTHESIS", "REFERENCE_DECISION"}
                    ],
                )
                record = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    profile_id=profile["id"],
                    **{
                        k: prf(pred, want) for k, pred, want in zip(NAMES, actual, gold)
                    },
                    failure=failure,
                    seconds=time.monotonic() - started,
                    new_forwards=enc.forward_calls - before,
                    native=space.stats(),
                    pending=len(p.work(msg.message_id)),
                    global_state=state,
                    assignments=assignments,
                    registered=len(registered),
                )
                records.append(record)
                save(
                    output / "records" / f"{index}-{arm.replace('/', '-')}.json", record
                )
                print(
                    json.dumps(
                        dict(
                            document=index,
                            arm=arm,
                            seconds=record["seconds"],
                            failure=failure,
                        )
                    ),
                    flush=True,
                )
        if split == "regression15":
            import numpy as np
            from perception.role_evidence import token_rows

            cache = ROOT / "role-regression15-encoding"
            cache.mkdir(exist_ok=True)
            vectors = enc.encode(row["text"], token_rows(doc))[0]["mean-prefix"]
            np.savez_compressed(cache / f"{index}.npz", tokens=vectors)
    summary = aggregate(records, "arm", NAMES)
    for arm, value in summary.items():
        own = [r for r in records if r["arm"] == arm]
        value["seconds"] = sum(r["seconds"] for r in own)
        value["failures"] = sum(bool(r["failure"]) or r["pending"] > 0 for r in own)
    result = dict(
        phase=phase,
        records=records,
        summary=summary,
        forwards=enc.forward_calls,
        tokens=enc.tokens,
        profiles={n: str(p.resolve()) for n, p in paths.items()},
    )
    save(output / "results.json", result)
    print(
        json.dumps(
            dict(
                documents=len(data),
                arms=len(paths),
                forwards=enc.forward_calls,
                failures=sum(bool(r["failure"]) for r in records),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--resume-from")
    a = p.parse_args()
    run(a.phase, a.output, a.limit, a.resume_from)
