"""Read-back native graph, chunk and PropBank-head component diagnostics."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.atom_lattice import occurrence
from perception.atom_pipeline import AtomPipeline, seed_atoms, role
from perception.atomspace import AtomSpace, canonical
from perception.composition import (
    CompositionalPipeline,
    RoleLattice,
    event_frames,
    native_frames,
    ENTITY_KINDS,
)
from perception.contextual import ContextPipeline, RankedLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle9_evaluate import score, sets, prf, oracle, query_diagnostic
from .cycle10_graphs import cluster_scores, mapped_relations
from .cycle11_common import cohort, message, interval

ROLE_MAP = {
    "agent": "ARG0",
    "patient": "ARG1",
    "participant": "ARG1",
    "owner": "ARG0",
    "possessed": "ARG1",
    "recipient": "ARG2",
    "destination": "ARG2",
    "location": "ARGM-LOC",
    "speaker": "ARG0",
    "thinker": "ARG0",
    "person": "ARG0",
    "relative": "ARG1",
    "part": "ARG1",
    "whole": "ARG2",
    "value": "ARG2",
}
ARMS = [
    "baseline",
    "chunks-only",
    "no-link",
    "lexical",
    "strict",
    "balanced",
    "no-roles",
    "no-feedback",
    "full",
    "gold-span",
    "gold-referent",
    "gold-relation",
    "gold-atom",
]


def aggregate(records, arm_key, metric_keys):
    result = {}
    for arm in sorted({r[arm_key] for r in records}):
        rows = [r for r in records if r[arm_key] == arm]
        summary = {}
        for key in metric_keys:
            counts = {
                k: sum(r[key][k] for r in rows) for k in ("tp", "predicted", "gold")
            }
            counts.update(
                macro_f1=float(np.mean([r[key]["f1"] for r in rows])),
                micro_precision=counts["tp"] / max(1, counts["predicted"]),
                micro_recall=counts["tp"] / max(1, counts["gold"]),
                micro_f1=2
                * counts["tp"]
                / max(1, counts["predicted"] + counts["gold"]),
            )
            summary[key] = counts
        result[arm] = dict(
            documents=len(rows),
            failures=sum(bool(r.get("failure")) for r in rows),
            metrics=summary,
        )
    return result


def grouped_contrast(records, arm, baseline, key, arm_key="arm"):
    paired = defaultdict(dict)
    for r in records:
        paired[r["id"]][r[arm_key]] = r
    grouped = defaultdict(list)
    for rows in paired.values():
        if arm in rows and baseline in rows:
            grouped[rows[arm]["source"]].append(
                rows[arm][key]["f1"] - rows[baseline][key]["f1"]
            )
    return interval([np.mean(v) for v in grouped.values()])


class GoldEntityLattice(RoleLattice):
    def __init__(self, base, gold):
        super().__init__("role", 64)
        self.nlp = base.nlp
        self.gold = gold

    def extract(self, msg, mode="hierarchical", aliases=()):
        doc, rows, _, detail = super().extract(msg, mode, aliases)
        output = {
            r["id"]: r
            for r in rows
            if set(r["kinds"]) & {"VERB", "AUX", "PREDICATE_TRIGGER"}
        }
        for cluster in self.gold["clusters"]:
            for m in cluster["mentions"]:
                span = doc.char_span(m["start"], m["end"], alignment_mode="expand")
                r = occurrence(
                    msg,
                    [[m["start"], m["end"]]],
                    ["GOLD_SPAN", "ENTITY"],
                    span.root.i if span else None,
                )
                output[r["id"]] = r
                if span:
                    t = span.root
                    h = occurrence(
                        msg, [[t.idx, t.idx + len(t.text)]], ["ARGUMENT_HEAD"], t.i
                    )
                    output.setdefault(h["id"], h)
        detail.update(
            oracle="All gold mention spans plus explicit charged oracle heads; not a matched-budget automatic arm",
            retained=len(output),
        )
        return doc, list(output.values()), [], detail


def graphs(split, output, runtime, selection="role", identity_policy="strict"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = RoleLattice(selection, 64)
    records = []
    for index, row in enumerate(cohort(split)):
        msg = message(row)
        base.parse(msg)
        for arm in ARMS:
            began = time.perf_counter()
            failure = None
            stages = []
            with AtomSpace(output / "stores" / f"{index}-{arm}", runtime) as space:
                space.apply("seed", seed_atoms())
                if arm == "baseline":
                    ex = RankedLattice("ranked", 64)
                    ex.nlp = base.nlp
                    pipeline = ContextPipeline(space, ex, feedback=True)
                elif arm == "chunks-only":
                    pipeline = ContextPipeline(space, base, feedback=True)
                else:
                    ex = (
                        GoldEntityLattice(base, row["labels"])
                        if arm == "gold-span"
                        else base
                    )
                    policy = {
                        "no-link": "none",
                        "lexical": "lexical",
                        "strict": "strict",
                        "balanced": "balanced",
                    }.get(arm, identity_policy)
                    pipeline = CompositionalPipeline(
                        space,
                        ex,
                        identity_policy=policy,
                        roles=arm != "no-roles",
                        feedback=arm != "no-feedback",
                        attention=arm == "full",
                    )
                try:
                    stages = pipeline.run(
                        msg,
                        Budget(60, 5),
                        0 if arm == "gold-atom" else 4 if arm == "full" else 2,
                    )
                    if arm.startswith("gold-"):
                        oracle(space, msg, row["labels"], arm)
                except Exception as error:
                    failure = type(error).__name__ + ": " + str(error)
                metrics = score(
                    space, row["labels"], arm if arm.startswith("gold-") else None
                )
                metrics["clusters"] = cluster_scores(space, row["labels"])
                metrics["mapped_relation"] = mapped_relations(space, row["labels"])
                result = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    **metrics,
                    failure=failure,
                    seconds=time.perf_counter() - began,
                    stages=stages,
                    native_frames=len(native_frames(space, msg.conversation_id)),
                    query=query_diagnostic(space, row["labels"], msg)
                    if arm == "gold-atom" and not failure
                    else None,
                )
                records.append(result)
                save(output / f"{index}-{arm}.json", result)
        if index % 8 == 0:
            print(
                json.dumps(dict(kind="graph", completed=index + 1, split=split)),
                flush=True,
            )
    summary = aggregate(records, "arm", ["span", "coreference", "relation"])
    contrasts = {
        a: {
            k: grouped_contrast(records, a, "baseline", k)
            for k in ["span", "coreference", "relation"]
        }
        for a in ARMS[1:]
        if not a.startswith("gold-")
    }
    save(
        output / "results.json",
        dict(
            split=split,
            summary=summary,
            contrasts=contrasts,
            records=records,
            full_semantic_gate="BLOCKED_ANNOTATION",
        ),
    )
    print(json.dumps(summary))


def overlap_metric(predicted, gold):
    p, g = sorted(predicted), sorted(gold)
    matrix = np.asarray(
        [
            [
                max(0, min(b, d) - max(a, c)) / max(1, max(b, d) - min(a, c))
                for c, d in g
            ]
            for a, b in p
        ]
    )
    hits = 0
    if matrix.size:
        i, j = linear_sum_assignment(-matrix)
        hits = sum(matrix[a, b] >= 0.5 for a, b in zip(i, j))
    return dict(
        tp=int(hits),
        predicted=len(p),
        gold=len(g),
        precision=hits / max(1, len(p)),
        recall=hits / max(1, len(g)),
        f1=2 * hits / max(1, len(p) + len(g)),
    )


def chunks(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = RoleLattice()
    records = []
    for dataset in ("component", "role"):
        for row in cohort(split, dataset=dataset):
            msg = message(row)
            base.parse(msg)
            gold = (
                sets(row["labels"])[0]
                if dataset == "component"
                else {
                    tuple(a["head"])
                    for e in row["labels"]["events"]
                    for a in e["arguments"]
                }
            )
            for budget in (32, 64, 96):
                for policy in ("ranked", "syntactic", "hierarchical", "role"):
                    ex = RoleLattice(policy, budget)
                    ex.nlp = base.nlp
                    began = time.perf_counter()
                    doc, rows, edges, detail = ex.extract(msg)
                    selected = {
                        tuple(r["components"][0])
                        for r in rows
                        if set(r["kinds"]) & ENTITY_KINDS
                    }
                    triggers = {
                        tuple(r["components"][0])
                        for r in rows
                        if "PREDICATE_TRIGGER" in r["kinds"] or "VERB" in r["kinds"]
                    }
                    record = dict(
                        id=row["id"],
                        source=row["source"],
                        dataset=dataset,
                        selection=policy,
                        budget=budget,
                        arm=f"{dataset}-{policy}-{budget}",
                        exact=prf(selected, gold),
                        overlap=overlap_metric(selected, gold),
                        proposals=len(rows),
                        nesting=len(edges),
                        seconds=time.perf_counter() - began,
                        detail=detail,
                    )
                    if dataset == "role":
                        record["trigger"] = prf(
                            triggers,
                            {tuple(e["trigger"]) for e in row["labels"]["events"]},
                        )
                    records.append(record)
    save(
        output / "results.json",
        dict(
            split=split,
            summary=aggregate(records, "arm", ["exact", "overlap"]),
            records=records,
            semantic_coverage="Entity spans and PropBank argument heads only; proposition coverage unavailable",
            overlap_threshold=0.5,
        ),
    )


class RoleOracleLattice(RoleLattice):
    def __init__(self, base, gold, mode):
        super().__init__("role", 64)
        self.nlp = base.nlp
        self.gold = gold
        self.oracle_mode = mode

    def extract(self, msg, mode="hierarchical", aliases=()):
        doc, rows, edges, detail = super().extract(msg, mode, aliases)
        out = {r["id"]: r for r in rows}
        for event in self.gold["events"]:
            spans = [(event["trigger"], "PREDICATE_TRIGGER")]
            if self.oracle_mode in {"gold-spans", "gold-all"}:
                spans += [(a["head"], "ARGUMENT_HEAD") for a in event["arguments"]]
            for span, kind in spans:
                value = doc.char_span(*span, alignment_mode="expand")
                r = occurrence(msg, [span], [kind], value.root.i if value else None)
                if r["id"] in out:
                    out[r["id"]]["kinds"] = sorted(
                        set(out[r["id"]]["kinds"] + r["kinds"])
                    )
                else:
                    out[r["id"]] = r
        return (
            doc,
            list(out.values()),
            edges,
            dict(detail, oracle=self.oracle_mode, retained=len(out)),
        )


class RoleOraclePipeline(CompositionalPipeline):
    def __init__(self, *args, gold, oracle_mode, **kwargs):
        super().__init__(*args, **kwargs)
        self.gold = gold
        self.oracle_mode = oracle_mode

    def _event_frames(self, doc):
        automatic, counts = event_frames(doc)
        gold_by = {tuple(e["trigger"]): e for e in self.gold["events"]}
        by_token = {f["trigger"]: f for f in automatic}
        frames = []
        for e in self.gold["events"]:
            span = doc.char_span(*e["trigger"], alignment_mode="expand")
            if not span:
                continue
            t = span.root
            existing = by_token.get(t.i)
            if self.oracle_mode == "gold-labels" and existing is None:
                continue
            f = (
                dict(existing)
                if existing
                else dict(
                    trigger=t.i,
                    kind=t.lemma_.casefold(),
                    roles=[("agent", c.i) for c in t.children if c.dep_ == "nsubj"]
                    + [
                        ("patient", c.i)
                        for c in t.children
                        if c.dep_ in {"dobj", "obj"}
                    ],
                    form="GOLD_TRIGGER",
                    trigger_parts=[e["trigger"]],
                    extra={},
                    embedded_in=None,
                )
            )
            if self.oracle_mode in {"gold-spans", "gold-all"}:
                f["roles"] = []
                for arg in e["arguments"]:
                    a = doc.char_span(*arg["head"], alignment_mode="expand")
                    if a:
                        # Gold spans with predicted labels is a separate oracle.
                        label = (
                            (
                                "agent"
                                if a.root.dep_ == "nsubj"
                                else "patient"
                                if a.root.dep_ in {"dobj", "obj", "nsubjpass"}
                                else "UNKNOWN"
                            )
                            if self.oracle_mode == "gold-spans"
                            else "external:" + arg["role"]
                        )
                        f["roles"].append((label, a.root.i))
            elif self.oracle_mode == "gold-labels":
                roles = []
                for _, i in f["roles"]:
                    labels = [
                        a["role"]
                        for a in e["arguments"]
                        if tuple(a["head"])
                        == (doc[i].idx, doc[i].idx + len(doc[i].text))
                    ]
                    roles.extend(
                        ("external:" + label, i) for label in labels or ["UNKNOWN"]
                    )
                f["roles"] = roles
            frames.append(f)
        if self.oracle_mode == "gold-labels":
            frames.extend(
                f
                for f in automatic
                if (
                    doc[f["trigger"]].idx,
                    doc[f["trigger"]].idx + len(doc[f["trigger"]].text),
                )
                not in gold_by
            )
        return frames, dict(counts, oracle=self.oracle_mode)


def role_readback(space, msg, doc):
    occurrences = {a[1]: a for a in space.atoms("Occurrence")}
    references = defaultdict(set)
    for a in space.atoms("Reference"):
        o = occurrences.get(a[1])
        if (
            o
            and len(o[3]) == 1
            and any((t.idx, t.idx + len(t.text)) == tuple(o[3][0]) for t in doc)
        ):
            references[a[2]].add(tuple(o[3][0]))
    evidences = {a[1]: a for a in space.atoms("Evidence")}
    metadata = {p[4][0]: p[4] for p in space.atoms("Proposal") if p[2] == "EVENT_FRAME"}
    triggers = set()
    arguments = set()
    labeled = set()
    grouped = set()
    for claim in AtomPipeline(space).current_claims(msg.conversation_id):
        event = role(claim["expression"], "event")
        if event is None:
            continue
        evidence = evidences.get(claim["evidence"])
        own = occurrences.get(evidence[3]) if evidence else None
        if not own:
            continue
        start = own[3][0][0]
        token = next((t for t in doc if t.idx == start), None)
        if token is None:
            continue
        trigger = (token.idx, token.idx + len(token.text))
        triggers.add(trigger)
        event_args = []
        for a in claim["expression"][2:]:
            if a[1] in {"event", "content", "kind"}:
                continue
            label = (
                a[1].split(":", 1)[1]
                if a[1].startswith("external:")
                else ROLE_MAP.get(a[1], "UNMAPPED:" + a[1])
            )
            values = (
                a[2][1:]
                if isinstance(a[2], list) and a[2][0] == "Participants"
                else [a[2]]
            )
            spans = set()
            for value in values:
                if isinstance(value, str):
                    spans.update(references.get(value, set()))
            if event in metadata:
                indices = [
                    i
                    for name, i in metadata[event][4]
                    if name == a[1] or a[1] == "argument"
                ]
                spans &= {(doc[i].idx, doc[i].idx + len(doc[i].text)) for i in indices}
            elif spans:
                # Frozen baseline lacks role-span binding: nearest native occurrence.
                spans = {min(spans, key=lambda s: abs(s[0] - trigger[0]))}
            for span in spans:
                arguments.add((trigger, span))
                labeled.add((trigger, span, label))
                event_args.append((span, label))
        grouped.add((trigger, tuple(sorted(event_args))))
    return triggers, arguments, labeled, grouped


def roles(split, output, runtime, selection="role"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = RoleLattice(selection, 64)
    records = []
    arms = [
        "baseline",
        "dependency",
        "composition",
        "no-roles",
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
                if arm in {"baseline", "dependency"}:
                    ex = RankedLattice(
                        "ranked" if arm == "baseline" else "syntactic", 64
                    )
                    ex.nlp = base.nlp
                    p = ContextPipeline(s, ex, feedback=False)
                elif arm.startswith("gold-"):
                    ex = RoleOracleLattice(base, gold, arm)
                    p = RoleOraclePipeline(s, ex, gold=gold, oracle_mode=arm)
                else:
                    p = CompositionalPipeline(s, base, roles=arm != "no-roles")
                try:
                    p.run(msg, Budget(60, 3), 2)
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
                k: grouped_contrast(records, "composition", "baseline", k)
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
    p.add_argument("--kind", choices=["graphs", "chunks", "roles"], required=True)
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--selection", default="role")
    p.add_argument("--identity-policy", default="strict")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    if a.kind == "graphs":
        graphs(a.split, a.output, a.runtime, a.selection, a.identity_policy)
    elif a.kind == "chunks":
        chunks(a.split, a.output)
    else:
        roles(a.split, a.output, a.runtime, a.selection)
