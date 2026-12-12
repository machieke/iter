"""Independent role components from actual native readback; full graph gold unavailable."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from perception.atom_pipeline import seed_atoms
from perception.atomspace import AtomSpace
from perception.composition import CompositionalPipeline, RoleLattice
from perception.contextual import ContextPipeline, RankedLattice
from perception.lazy_grounding import LazyPipeline
from perception.joint_grounding import JointPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle9_evaluate import prf
from .cycle11_evaluate import (
    ROLE_MAP,
    RoleOracleLattice,
    RoleOraclePipeline,
    role_readback,
    aggregate,
)
from .cycle13_common import cohort, message, interval


def grouped_contrast(records, arm, baseline, key, arm_key="arm"):
    by_source = defaultdict(list)
    groups = defaultdict(dict)
    for r in records:
        groups[r["id"]][r[arm_key]] = r
    for rows in groups.values():
        by_source[rows[arm]["source"]].append(
            rows[arm][key]["f1"] - rows[baseline][key]["f1"]
        )
    return interval([sum(v) / len(v) for v in by_source.values()])


def roles(split, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = RoleLattice("role", 64)
    reg = json.loads(
        Path(
            "docs/semantic-perception/cycle-13-registration-selection.json"
        ).read_text()
    )
    selected = RegistrationLattice(reg["policy"], reg["cap"])
    records = []
    arms = [
        "baseline",
        "frozen-composition",
        "composition",
        "independent",
        "joint",
        "gold-triggers",
        "gold-spans",
        "gold-labels",
        "gold-all",
    ]
    for index, row in enumerate(cohort(split, dataset="role")):
        msg = message(row)
        doc = base.parse(msg)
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
        for arm in arms:
            began = time.perf_counter()
            failure = None
            with AtomSpace(output / "stores" / f"{index}-{arm}", runtime) as s:
                s.apply("seed", seed_atoms())
                if arm == "baseline":
                    ex = RankedLattice(
                        "ranked" if arm == "baseline" else "syntactic", 64
                    )
                    ex.nlp = base.nlp
                    p = ContextPipeline(s, ex, feedback=False)
                elif arm.startswith("gold-"):
                    ex = RoleOracleLattice(base, gold, arm)
                    p = RoleOraclePipeline(s, ex, gold=gold, oracle_mode=arm)
                elif arm == "frozen-composition":
                    p = CompositionalPipeline(s, base)
                elif arm in {"independent", "joint"}:
                    selected.nlp = base.nlp
                    p = JointPipeline(
                        s,
                        selected,
                        selector="syntax",
                        selected_budget=64,
                        composition=arm,
                    )
                else:
                    selected.nlp = base.nlp
                    p = LazyPipeline(s, selected)
                try:
                    p.run(msg, Budget(120, 5000), 4) if arm in {
                        "composition",
                        "independent",
                        "joint",
                    } else p.run(msg, Budget(60, 3), 2)
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                pt, pa, pl, pg = role_readback(s, msg, doc)
                record = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    trigger=prf(pt, gt),
                    argument=prf(pa, ga),
                    role=prf(pl, gl),
                    grouping=prf(pg, gg),
                    direction_errors=sum(
                        (t, h, "ARG1" if label == "ARG0" else "ARG0") in gl
                        for t, h, label in pl
                        if label in {"ARG0", "ARG1"}
                    ),
                    unmapped_predictions=sum(
                        label.startswith("UNMAPPED:") for _, _, label in pl
                    ),
                    failure=failure,
                    seconds=time.perf_counter() - began,
                    native=s.stats(),
                    trigger_by_gold_pos={
                        pos: prf(
                            pt
                            & {
                                tuple(e["trigger"])
                                for e in gold["events"]
                                if e["pos"] == pos
                            },
                            {
                                tuple(e["trigger"])
                                for e in gold["events"]
                                if e["pos"] == pos
                            },
                        )
                        for pos in sorted({e["pos"] for e in gold["events"]})
                    },
                )
                records.append(record)
        if index % 16 == 0:
            print(
                json.dumps(dict(kind="roles", completed=index + 1, split=split)),
                flush=True,
            )
    save(
        output / "results.json",
        dict(
            split=split,
            summary=aggregate(
                records, "arm", ["trigger", "argument", "role", "grouping"]
            ),
            records=records,
            contrasts={
                k: grouped_contrast(records, "joint", "frozen-composition", k)
                for k in ["trigger", "argument", "role", "grouping"]
            },
            mapping=ROLE_MAP,
            mapping_scope="Explicit approximate role-head diagnostic: ARG0/ARG1 are sense-dependent and not universally Agent/Patient; unmapped labels retained",
            oracle_scope="Explicit gold interventions; no full contextual graph score",
            local_srl_model="UNAVAILABLE: no pinned legally audited local SRL asset admitted",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    roles(a.split, a.output, a.runtime)
