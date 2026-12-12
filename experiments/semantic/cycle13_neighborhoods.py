"""Native candidate saturation curves and shared-context auxiliary pooling."""

import argparse
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from perception.atomspace import AtomSpace, identity, variable as V
from perception.lazy_grounding import LazyPipeline
from perception.lazy_encoder import LazyContextEncoder
from perception.registration_lattice import RegistrationLattice, ENTITY
from perception.semantic_selection import MentionRanker, select
from perception.semantic_neighborhoods import candidates, POLICIES
from perception.context_relations import relation_rows
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle10_relations import targets
from .cycle13_common import ROOT, cohort, message
from .cycle13_selection import cache_vectors


def run(split, cache, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    decision = json.loads(
        Path("docs/semantic-perception/cycle-13-selector-development.json").read_text()
    )
    cell = decision["winner"]
    model = None
    if cell["model"] != "heuristic":
        model = MentionRanker.load(ROOT / "selector-fits" / f"{cell['model']}.npz")
    ex = RegistrationLattice("high-recall", 512)
    enc = LazyContextEncoder(".semantic/cycle-4/models/1", output / "views", ROOT)
    records = []
    for i, row in enumerate(cohort(split)):
        m = message(row)
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        vectors = cache_vectors(cache, i, row)
        with AtomSpace(output / "stores" / str(i), runtime) as space:
            p = LazyPipeline(space, ex)
            p.register(m, Budget(120, 0))
            registered = p.rows(m.message_id)
            doc = ex.parse(m)
            active, unary, _, selection = select(
                doc,
                registered,
                ranker=model,
                vectors=vectors,
                method=cell["method"],
                budget=cell["budget"],
                factor=cell["factor"],
            )
            unary = dict(zip([r["id"] for r in registered], map(float, unary)))
            endpoints = [r for r in registered if set(r["kinds"]) & ENTITY]
            byid = {r["id"]: n for n, r in enumerate(endpoints)}
            specs = {k: header["specs"][k] for k in ["gold", "union"]}
            allrows = {r["id"]: r for r in header["rows"]}
            local = []
            for policy in POLICIES:
                full_pairs, shared_cost = candidates(
                    doc,
                    registered,
                    active,
                    vectors=vectors,
                    unary=unary,
                    policy=policy,
                    limit=512,
                )
                for cap in [64, 128, 256, 512]:
                    arm = f"{policy}/{cap}"
                    pairs = full_pairs[:cap]
                    cost = dict(
                        shared_cost,
                        limit=cap,
                        retained=len(pairs),
                        shared_prefix_search=True,
                        cost_scope="Full bounded search charged to each cap; same deterministic prefix; pooling and native readback separately charged",
                    )
                    atom = [
                        "Proposal",
                        identity("neighborhood-cell", m.message_id, arm),
                        "NEIGHBORHOOD_COMPARISON",
                        m.message_id,
                        [arm, [list(t) for t in pairs]],
                        "UNVERIFIED_NOT_SUPPORT",
                    ]
                    space.apply(atom[1], [atom])
                    values = space.query(
                        [
                            "Proposal",
                            V("p"),
                            "NEIGHBORHOOD_COMPARISON",
                            m.message_id,
                            [arm, V("pairs")],
                            "UNVERIFIED_NOT_SUPPORT",
                        ],
                        V("pairs"),
                    )[0]
                    indices = [(byid[a], byid[b]) for a, b, _ in values]
                    aux, lookup = relation_rows(m, doc, endpoints, indices)
                    spec = dict(
                        rows=endpoints, pairs=indices, lookup=lookup, counts=cost
                    )
                    labs, owners, gold = targets(spec, row["labels"], False)
                    covered = {
                        (h, label, t)
                        for ii, jj in indices
                        for h, label, t in gold
                        if h in owners[ii] and t in owners[jj]
                    }
                    distance = {}
                    for ii, jj in indices:
                        d = abs(endpoints[ii]["sentence"] - endpoints[jj]["sentence"])
                        key = "local" if d == 0 else "cross-sentence"
                        distance[key] = distance.get(key, 0) + 1
                    local.append(
                        dict(
                            id=row["id"],
                            source=row["source"],
                            arm=arm,
                            policy=policy,
                            cap=cap,
                            candidate_coverage=len(covered),
                            gold_relations=len(gold),
                            candidate_recall=len(covered) / max(1, len(gold)),
                            candidate_count=len(values),
                            cost=cost,
                            by_relation_type={
                                label: dict(
                                    gold=sum(t[1] == label for t in gold),
                                    covered=sum(t[1] == label for t in covered),
                                )
                                for label in sorted({t[1] for t in gold})
                            },
                            by_distance=distance,
                            selected=len(active),
                        )
                    )
                    if cap == 256:
                        specs[policy] = spec
                        for r in aux:
                            allrows.setdefault(r["id"], r)
            missing = [r for r in allrows.values() if r["id"] not in vectors]
            extra_cost = {}
            if missing:
                outputs, extra_cost = enc.encode(row["text"], missing)
                vectors.update(
                    {r["id"]: v for r, v in zip(missing, outputs["mean-prefix"])}
                )
            ordered = list(allrows.values())
            np.savez_compressed(
                output / f"{i}.npz", bge=np.asarray([vectors[r["id"]] for r in ordered])
            )
            save(
                output / f"{i}.json",
                dict(
                    header,
                    rows=ordered,
                    specs=specs,
                    array_sha256=sha(output / f"{i}.npz"),
                    extra_cost=extra_cost,
                    selection=selection,
                    contract=asdict(enc.contracts["mean-prefix"]),
                ),
            )
            records += local
        print(json.dumps(dict(completed=i + 1)), flush=True)
    summary = {
        arm: dict(
            documents=len(group := [r for r in records if r["arm"] == arm]),
            recall=float(np.mean([r["candidate_recall"] for r in group])),
            candidates=sum(r["candidate_count"] for r in group),
            seconds=sum(r["cost"]["seconds"] for r in group),
            scans=sum(r["cost"].get("scanned", 0) for r in group),
        )
        for arm in sorted({r["arm"] for r in records})
    }
    winner = min(
        POLICIES,
        key=lambda p: (
            -summary[p + "/256"]["recall"],
            summary[p + "/256"]["candidates"],
            POLICIES.index(p),
        ),
    )
    save(
        output / "results.json",
        dict(
            records=records,
            summary=summary,
            winner=winner,
            neural=dict(forwards=enc.forward_calls, tokens=enc.tokens),
            scope="Native registered endpoints and comparison proposal readback; offline cells include bounded search, not production scheduling latency",
        ),
    )
    save(
        output / "summary.json",
        dict(
            documents=len(cohort(split)),
            successful_documents=len(cohort(split)),
            failed_documents=[],
            contract=asdict(enc.contracts["mean-prefix"]),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.split, a.cache, a.output, a.runtime)
