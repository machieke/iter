"""Matched integrated role treatments evaluated through actual native propositions."""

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
from perception.scheduling import Budget
from .cycle14_common import ROOT, cohort, message
from .cycle14_runtime import configuration, RUNTIME, REPO
from .cycle11_evaluate import role_readback, aggregate
from .cycle9_evaluate import prf
from .cycle4_corpus import save


def profiles(output, final=False):
    template = json.loads(
        (
            REPO / "docs/semantic-perception/cycle-14-integrated-reference.json"
        ).read_text()
    )
    for artifact in template["artifacts"].values():
        artifact["path"] = str(
            (REPO / "docs/semantic-perception" / artifact["path"]).resolve()
        )
    values = {"reference": template}
    fits = json.loads((ROOT / "role-fits/fits.json").read_text())["fits"]
    if final:
        lock = json.loads(
            (REPO / "docs/semantic-perception/cycle-14-selection.json").read_text()
        )
        names = [lock["role"]["model"]]
    else:
        names = [n for n, v in fits.items() if v["seed"] == 0]
    for name in names:
        for assignment in ["independent", "joint"]:
            row = copy.deepcopy(template)
            row["name"] = "cycle14-role-" + name + "-" + assignment
            row["role_local"].update(
                scorer="contextual" if fits[name]["contextual"] else "syntax",
                assignment=assignment,
            )
            row["artifacts"]["role"] = dict(
                path=str(Path(fits[name]["path"]).resolve()),
                sha256=fits[name]["sha256"],
            )
            values[name + "/" + assignment] = row
    paths = {}
    for name, value in values.items():
        p = output / "profiles" / (name.replace("/", "-") + ".json")
        save(p, value)
        paths[name] = p
    return paths


def run(split, output, limit=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "profiles").mkdir()
    (output / "records").mkdir()
    paths = profiles(output, split in {"final", "regression"})
    data = cohort(split, dataset="role")
    data = data[:limit] if limit else data
    ex = RegistrationLattice("high-recall", 512)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", ROOT / "component-views", ROOT, verification=True
    )
    records = []
    for index, row in enumerate(data):
        msg = message(row)
        doc, registered, _, _ = ex.extract(msg)
        gold = row["labels"]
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
        for arm, path in paths.items():
            began = time.monotonic()
            before = enc.forward_calls
            failure = None
            store = output / "stores" / f"{index}-{arm.replace('/', '-')}"
            with AtomSpace(store, RUNTIME) as space:
                cfg = configuration(output, profile=path.resolve())
                p, profile = build_pipeline(space, cfg)
                p.encoder = enc
                p.extractor = ex
                publish_profile(space, profile)
                space.apply("contextual-seeds-v1", seed_atoms())
                try:
                    p.run(msg, Budget(180, 10000))
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                pt, pa, pl, pg = role_readback(space, msg, doc)
                record = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    profile_id=profile["id"],
                    trigger=prf(pt, gt),
                    argument=prf(pa, ga),
                    role=prf(pl, gl),
                    grouping=prf(pg, gg),
                    failure=failure,
                    seconds=time.monotonic() - began,
                    new_forwards=enc.forward_calls - before,
                    native=space.stats(),
                    unmapped_predictions=sum(
                        label.startswith("UNMAPPED:") for _, _, label in pl
                    ),
                    direction_errors=sum(
                        (t, h, "ARG1" if label == "ARG0" else "ARG0") in gl
                        for t, h, label in pl
                        if label in {"ARG0", "ARG1"}
                    ),
                    gold_arguments=len(ga),
                    registered_gold_arguments=sum(
                        any(r["components"] == [list(head)] for r in registered)
                        for _, head in ga
                    ),
                    trigger_misses=sorted(gt - pt),
                    attachment_misses=sorted(ga - pa),
                    role_errors=sorted(gl - pl),
                    grouping_misses=len(gg - pg),
                    pending=len(p.work(msg.message_id)),
                    role_local_activations=sum(
                        a[2] == "ROLE_ACTIVATION" for a in space.atoms("Proposal")
                    ),
                )
                records.append(record)
                save(
                    output / "records" / f"{index}-{arm.replace('/', '-')}.json", record
                )
        if index % 4 == 0:
            print(
                json.dumps(
                    dict(split=split, completed=index + 1, forwards=enc.forward_calls)
                ),
                flush=True,
            )
    summary = aggregate(records, "arm", ["trigger", "argument", "role", "grouping"])
    result = dict(
        split=split,
        summary=summary,
        records=records,
        forwards=enc.forward_calls,
        tokens=enc.tokens,
        scope="Actual integrated native readback; UP heads and frame-specific PropBank labels; no full-context claim",
    )
    save(output / "results.json", result)
    if split == "development" and limit is None:
        candidates = [
            (
                v["metrics"]["role"]["macro_f1"],
                v["metrics"]["grouping"]["macro_f1"],
                int(n.startswith("syntax")),
                int(n.split("/")[0].split("-")[1]),
                int(n.endswith("independent")),
                n,
            )
            for n, v in summary.items()
            if n != "reference"
        ]
        winner = max(candidates)[-1]
        chosen = winner.split("/")[0]
        save(
            "docs/semantic-perception/cycle-14-role-development.json",
            dict(
                model=chosen,
                assignment=winner.split("/")[1],
                summary=summary,
                reference=summary["reference"],
                native_failures=sum(bool(r["failure"]) for r in records),
                selection="Development roleF1, grouping, syntax then larger regularization; independent wins exact assignment tie",
                confirmatory_final_groups=54,
            ),
        )
    print(
        json.dumps(
            dict(
                split=split,
                documents=len(data),
                arms=len(paths),
                failures=sum(bool(r["failure"]) for r in records),
                forwards=enc.forward_calls,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.split, a.output, a.limit)
