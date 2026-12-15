"""Per-triple native stage accounting and matched-role mechanism diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from perception.atomspace import AtomSpace, canonical
from perception.native_answers import role_readback
from perception.role_decisions import (
    candidates,
    unpack_hypothesis,
    features,
    RoleReadout,
    assign,
)
from perception.registration_lattice import RegistrationLattice
from perception.composition import event_frames
from perception.contracts import digest
from .cycle15_common import ROOT, OLD, cohort, message, paired
from .cycle14_runtime import RUNTIME
from .cycle14_oracles import gold_sets
from .cycle11_evaluate import aggregate
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle15_audit import ledger as historical_ledger
from perception.role_evidence import RoleScorer


def global_state(space):
    props = space.atoms("Proposal")
    active = {a[1] for a in space.atoms("Active")}
    selections = [p for p in props if p[2] == "SELECTION_SNAPSHOT" and p[1] in active]
    assert len(selections) == 1
    return dict(
        selected=sorted((c[0], c[1], c[2]) for c in selections[0][4][3]),
        bindings=sorted(
            (p[3], canonical(p[4])) for p in props if p[2] == "IDENTITY_BINDING"
        ),
    )


def run(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    directories = (
        [ROOT / "development-independent-v151", ROOT / "development-joint-v151"]
        if split == "development"
        else [ROOT / "roles-regression15"]
    )
    cells = {}
    for directory in directories:
        values = json.loads((directory / "results.json").read_text())
        for r in values["records"]:
            cells[(r["id"], r["arm"])] = (directory, r)
    ex = RegistrationLattice("high-recall", 512)
    records = []
    exact_case_audit = []
    population = []
    integrity = []
    assignment_pairs = {}
    for index, row in enumerate(cohort(split)):
        msg = message(row)
        doc, registered, _, _ = ex.extract(msg)
        tokens = {(t.idx, t.idx + len(t.text)): t.i for t in doc}
        automatic = {f["trigger"] for f in event_frames(doc)[0]}
        wanted = gold_sets(row["labels"])
        attach = sorted(wanted[1])
        for policy in ["entity", "registered"]:
            covered = {
                (t, h)
                for t, h in attach
                if tokens.get(t) in automatic
                and tokens.get(h) in candidates(doc, registered, tokens[t], policy)
            }
            population.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm=policy,
                    usable_attachment_recall=dict(
                        tp=len(covered),
                        gold=len(attach),
                        predicted=sum(
                            len(candidates(doc, registered, t, policy))
                            for t in automatic
                        ),
                    ),
                    trigger_population=sorted(automatic),
                    registered=len(registered),
                )
            )
        states = {}
        control_base = OLD / "role-development"
        local_index = index
        if split != "development":
            control_base = OLD / "roles-final"
            subset = json.loads(
                (OLD / "roles-final-recovery/execution-subset.json").read_text()
            )
            if index >= subset["start"]:
                local_index = index - subset["start"]
                assert subset["sources"][local_index] == row["id"]
                control_base = OLD / "roles-final-recovery"
        for control in ["reference", "context-10-0/independent"]:
            with AtomSpace(
                control_base / "stores" / f"{local_index}-{control.replace('/', '-')}",
                RUNTIME,
            ) as old_space:
                states["frozen:" + control] = global_state(old_space)
        for (rid, arm), (directory, cell) in cells.items():
            if rid != row["id"]:
                continue
            path = directory / "stores" / f"{index}-{arm.replace('/', '-')}"
            with AtomSpace(path, RUNTIME) as space:
                actual = role_readback(space, msg, doc)
                assert all(
                    cell[k] == prf(p, g)
                    for k, p, g in zip(
                        ["trigger", "argument", "role", "grouping"], actual, wanted
                    )
                )
                props = space.atoms("Proposal")
                frames = [
                    f
                    for p in props
                    if p[2] == "ROLE_ASSIGNMENTS_V15"
                    for f in unpack_hypothesis(p[4])["frames"]
                ]
                by_trigger = {f["trigger"]: f for f in frames}
                for frame in frames:
                    if (
                        arm.endswith("/joint")
                        and frame["receipt"].get("solver") == "exact"
                    ):
                        _, _, beam = assign(
                            doc,
                            frame["trigger"],
                            frame["heads"],
                            frame["evidence"],
                            "beam-diagnostic",
                        )
                        gap = frame["receipt"]["objective"] - beam["objective"]
                        assert gap >= -1e-10
                        exact_case_audit.append(
                            dict(
                                id=row["id"],
                                arm=arm,
                                trigger=frame["trigger"],
                                possible_assignments=frame["receipt"][
                                    "possible_assignments"
                                ],
                                beam_objective=beam["objective"],
                                exact_objective=frame["receipt"]["objective"],
                                gap=max(0.0, gap),
                            )
                        )
                states[arm] = global_state(space)
                if arm == "context-10-0/independent":
                    model = RoleScorer.load(OLD / "role-fits/context-10-0.npz")
                    with np.load(
                        ROOT / "role-regression15-encoding" / f"{index}.npz"
                    ) as z:
                        old_rows = historical_ledger(
                            row, doc, registered, model, z["tokens"], actual
                        )
                    records.extend(
                        dict(
                            r,
                            id=row["id"],
                            source=row["source"],
                            arm=arm,
                            output_bound_active=False,
                            output_bound_observation="Historical ledger reports exact output exclusions; no assignment hypothesis receipt",
                            composition_cap_causal=False,
                        )
                        for r in old_rows
                    )
                    continue
                for event in row["labels"]["events"]:
                    trigger = tuple(event["trigger"])
                    ti = tokens.get(trigger)
                    frame = by_trigger.get(ti)
                    head_map = (
                        {
                            h: (e, n)
                            for n, (h, e) in enumerate(
                                zip(frame["heads"], frame["evidence"])
                            )
                        }
                        if frame
                        else {}
                    )
                    role_counts = Counter(a["role"] for a in event["arguments"])
                    for arg in event["arguments"]:
                        head = tuple(arg["head"])
                        hi = tokens.get(head)
                        decision = head_map.get(hi)
                        own = [r for r in registered if r["components"] == [list(head)]]
                        alternatives = decision[0]["labels"] if decision else []
                        selected_labels = (
                            [
                                label.split(":", 1)[1]
                                for label, h in frame["selected_roles"]
                                if h == hi
                            ]
                            if frame
                            else []
                        )
                        policy_heads = (
                            candidates(doc, registered, ti, "registered")
                            if ti is not None
                            else []
                        )
                        same = (
                            ti is not None
                            and hi is not None
                            and doc[ti].sent.start == doc[hi].sent.start
                        )
                        best_utility = (
                            max(
                                (
                                    c["score"]
                                    for c in decision[0]["choices"]
                                    if c["roles"]
                                ),
                                default=None,
                            )
                            if decision
                            else None
                        )
                        historical = arm == "admission-only"
                        eligible_attachment = decision is not None and (
                            decision[0]["attachment"] > 0
                            if historical
                            else (best_utility > 0 or bool(selected_labels))
                        )
                        stages = dict(
                            trigger=ti in automatic,
                            occurrence=bool(own),
                            head_mapping=hi is not None,
                            kind=bool(own),
                            sentence=same,
                            candidate_cap=hi in policy_heads,
                            attachment=eligible_attachment,
                            assignment=bool(selected_labels),
                            label=arg["role"] in selected_labels,
                            native_activation=(trigger, head) in actual[1],
                            native_role=(trigger, head, arg["role"]) in actual[2],
                            grouping=(
                                trigger,
                                tuple(
                                    sorted(
                                        (tuple(a["head"]), a["role"])
                                        for a in event["arguments"]
                                    )
                                ),
                            )
                            in actual[3],
                        )
                        failed = [k for k, v in stages.items() if not v]
                        records.append(
                            dict(
                                id=row["id"],
                                source=row["source"],
                                arm=arm,
                                trigger=trigger,
                                head=head,
                                role=arg["role"],
                                occurrence_ids=[r["id"] for r in own],
                                stages=stages,
                                first_failure=failed[0] if failed else None,
                                overlapping_reasons=failed,
                                candidate_rank=policy_heads.index(hi) + 1
                                if hi in policy_heads
                                else None,
                                attachment_score=decision[0]["attachment"]
                                if decision
                                else None,
                                threshold=0,
                                threshold_domain="attachment"
                                if historical
                                else "choice utility; joint includes defeasible pair factors",
                                alternatives=alternatives,
                                selected_labels=selected_labels,
                                unresolved_or_unattached=not selected_labels,
                                output_heads=frame["receipt"].get("output_heads")
                                if frame
                                else None,
                                output_cap=8,
                                output_bound_active=frame is not None
                                and frame["receipt"].get("output_heads") == 8,
                                composition_cap=16,
                                composition_cap_causal=False,
                                strata=dict(
                                    pos=doc[hi].pos_ if hi is not None else "UNMAPPED",
                                    role=arg["role"],
                                    repeated_role=role_counts[arg["role"]] > 1,
                                    same_sentence=same,
                                    trigger_error=ti not in automatic,
                                    nested=any(
                                        r["head"] == hi
                                        and r["components"] != [list(head)]
                                        for r in registered
                                    ),
                                ),
                            )
                        )
                if arm not in {
                    "admission-only",
                    "reference",
                    "context-10-0/independent",
                }:
                    model, method = arm.rsplit("/", 1)
                    assignment_pairs.setdefault((row["id"], model), {})[method] = dict(
                        frames=frames,
                        argument=cell["argument"],
                        role=cell["role"],
                        grouping=cell["grouping"],
                    )
        if states:
            first = next(iter(states.values()))
            integrity.append(
                dict(
                    id=row["id"],
                    global_selection_equal=all(
                        v["selected"] == first["selected"] for v in states.values()
                    ),
                    identity_bindings_equal=all(
                        v["bindings"] == first["bindings"] for v in states.values()
                    ),
                    arms=len(states),
                )
            )
        if index % 8 == 0:
            print(json.dumps(dict(documents=index + 1)), flush=True)
    summaries = {}
    for arm in sorted({r["arm"] for r in records}):
        values = [r for r in records if r["arm"] == arm]
        summaries[arm] = dict(
            triples=len(values),
            attachments=len(
                {(r["source"], tuple(r["trigger"]), tuple(r["head"])) for r in values}
            ),
            occurrence_heads=len({(r["source"], tuple(r["head"])) for r in values}),
            first_failures=dict(Counter(r["first_failure"] for r in values)),
            overlaps=dict(Counter(k for r in values for k in r["overlapping_reasons"])),
            output_cap_active_triples=sum(r["output_bound_active"] for r in values),
            composition_cap_losses=0,
        )
    assignment = []
    for (rid, model), methods in assignment_pairs.items():
        if set(methods) != {"independent", "joint"}:
            continue
        left = {f["trigger"]: f for f in methods["independent"]["frames"]}
        right = {f["trigger"]: f for f in methods["joint"]["frames"]}
        assert set(left) == set(right)
        for trigger, a in left.items():
            b = right[trigger]
            assert a["heads"] == b["heads"] and a["evidence"] == b["evidence"], (
                "Unmatched assignment inputs"
            )
            assignment.append(
                dict(
                    id=rid,
                    model=model,
                    trigger=trigger,
                    admitted_heads=len(a["heads"]),
                    input_hash=digest([a["heads"], a["evidence"]]),
                    same_scores_and_alternatives=True,
                    changed=a["selected_roles"] != b["selected_roles"],
                    independent=a["receipt"],
                    joint=b["receipt"],
                )
            )
    result = dict(
        records=records,
        summary=summaries,
        population=population,
        admission_statistics=paired(
            population, "entity", "registered", "usable_attachment_recall"
        ),
        global_integrity=integrity,
        assignment_comparison=assignment,
        exact_case_beam_audit=exact_case_audit,
        scope="Automatic trigger/head populations fixed; all gold attachments and triples retained; active output bound is not alone proof of a causal cap loss",
    )
    save(output / "results.json", result)


def conditional(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fits = json.loads((ROOT / "role-fits/fits.json").read_text())["fits"]
    models = {n: RoleReadout.load(v["path"]) for n, v in fits.items()}
    ex = RegistrationLattice("high-recall", 512)
    records = []
    for index, row in enumerate(cohort("development")):
        doc, registered, _, _ = ex.extract(message(row))
        with np.load(OLD / "role-development-encoding" / f"{index}.npz") as z:
            vectors = z["tokens"]
        tokens = {(t.idx, t.idx + len(t.text)): t.i for t in doc}
        for name, model in models.items():
            predicted = [set(), set()]
            gold = [set(), set()]
            ceilings = Counter()
            oracles = {
                mode: [set(), set()]
                for mode in [
                    "inject-gold-retain-false",
                    "gold-only-universe",
                    "label-only",
                ]
            }
            for event in row["labels"]["events"]:
                trigger = tuple(event["trigger"])
                ti = tokens.get(trigger)
                truth = {(tuple(a["head"]), a["role"]) for a in event["arguments"]}
                gold[0].update((trigger, h) for h, _ in truth)
                gold[1].update((trigger, h, label) for h, label in truth)
                if ti is None:
                    continue
                heads = candidates(doc, registered, ti, "registered")
                gold_heads = {tokens[h] for h, _ in truth if h in tokens}
                ceilings["gold_heads"] += len(gold_heads)
                ceilings["admitted_gold_heads"] += len(gold_heads & set(heads))
                for mode, hh in [
                    ("automatic-conditional", heads),
                    ("inject-gold-retain-false", sorted(set(heads) | gold_heads)),
                    ("gold-only-universe", sorted(gold_heads)),
                ]:
                    # Oracle prediction only: injection deliberately retains false heads
                    # and can exceed32, unlike the bounded automatic assignment.
                    x = features(doc, [(ti, h) for h in hh], vectors, model.width)
                    ev = model.alternatives(x)
                    chosen = [max(e["choices"], key=lambda c: c["score"]) for e in ev]
                    order = sorted(
                        (i for i, c in enumerate(chosen) if c["roles"]),
                        key=lambda i: (-chosen[i]["score"], hh[i]),
                    )[:8]
                    target = (
                        predicted if mode == "automatic-conditional" else oracles[mode]
                    )
                    for i in order:
                        h = hh[i]
                        span = (doc[h].idx, doc[h].idx + len(doc[h].text))
                        target[0].add((trigger, span))
                        target[1].update(
                            (trigger, span, label) for label in chosen[i]["roles"]
                        )
                        if mode == "automatic-conditional":
                            oracles["label-only"][0].add((trigger, span))
                            labels = {label for sh, label in truth if sh == span}
                            oracles["label-only"][1].update(
                                (trigger, span, label)
                                for label in (labels or chosen[i]["roles"])
                            )
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    arm=name,
                    argument=prf(predicted[0], gold[0]),
                    role=prf(predicted[1], gold[1]),
                    ceilings=dict(ceilings),
                    oracles={
                        mode: dict(
                            argument=prf(values[0], gold[0]),
                            role=prf(values[1], gold[1]),
                        )
                        for mode, values in oracles.items()
                    },
                )
            )
    save(
        output / "results.json",
        dict(
            records=records,
            summary=aggregate(records, "arm", ["argument", "role"]),
            forwards=0,
            scope="Gold-trigger conditional classification and separately named candidate/label interventions; not automatic native complete propositions. Label oracle preserves unmatched accepted heads; gold-only removes false candidates whereas injection retains them.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="development")
    p.add_argument("--output", required=True)
    p.add_argument("--conditional", action="store_true")
    a = p.parse_args()
    conditional(a.output) if a.conditional else run(a.split, a.output)
