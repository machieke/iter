"""Post-final native-graph retrieval diagnostic; no primary selection changes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.atom_pipeline import AtomPipeline
from perception.atomspace import AtomSpace
from .cycle4_corpus import save
from .cycle9_evaluate import sets
from .cycle11_common import cohort, ROOT


def nodes(value):
    if isinstance(value, list):
        return [v for child in value[1:] for v in nodes(child)]
    return [] if value == "UNKNOWN" else [value]


def run(output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for i, row in enumerate(cohort("final")):
        header = json.loads((ROOT / "neural-final" / f"{i}.json").read_text())
        with np.load(ROOT / "neural-final" / f"{i}.npz", allow_pickle=False) as a:
            vectors = {
                tuple(r["components"][0]): v
                for r, v in zip(header["rows"], a["bge"])
                if len(r["components"]) == 1
            }
        # Open the actual full-arm native journal; never an oracle store.
        with AtomSpace(ROOT / "graph-final/stores" / f"{i}-full", runtime) as space:
            refs = {a[1]: a[2] for a in space.atoms("Reference")}
            observed = {
                tuple(a[3][0]): refs[a[1]]
                for a in space.atoms("Occurrence")
                if a[1] in refs and len(a[3]) == 1
            }
            concepts = defaultdict(set)
            for h in space.atoms("Hypothesis"):
                if h[3] != "UNKNOWN":
                    concepts[h[2]].add(h[3])
            roles = defaultdict(set)
            for claim in AtomPipeline(space).current_claims(row["id"]):
                for arg in claim["expression"][2:]:
                    if arg[1] not in {"event", "content"}:
                        for ref in nodes(arg[2]):
                            roles[ref].add(arg[1])
            native_stats = space.stats()
        spans, clusters, _, _ = sets(row["labels"])
        spans = sorted(spans)
        totals = {
            m: dict(
                occurrences=len(spans),
                antecedent_queries=0,
                missing_mentions=0,
                candidate_misses=0,
                top1=0,
                top8=0,
                rr=0.0,
                nil_gold=0,
                nil_correct=0,
            )
            for m in ["lexical", "contextual", "native-graph", "fused"]
        }
        for index, span in enumerate(spans):
            positive = [s for s in spans[:index] if clusters[s] & clusters[span]]
            candidates = [s for s in spans[:index] if s in observed][-32:]
            scores = []
            for candidate in candidates:
                graph = float(
                    bool(roles[observed.get(span)] & roles[observed[candidate]])
                ) + float(
                    bool(concepts[observed.get(span)] & concepts[observed[candidate]])
                )
                lexical = float(
                    row["text"][span[0] : span[1]].casefold()
                    == row["text"][candidate[0] : candidate[1]].casefold()
                )
                cosine = (
                    float(vectors[span] @ vectors[candidate])
                    if span in vectors and candidate in vectors
                    else 0.0
                )
                scores.append(
                    dict(
                        span=candidate,
                        lexical=lexical,
                        contextual=cosine,
                        **{"native-graph": graph},
                        fused=lexical + cosine + 0.25 * graph,
                    )
                )
            for method, total in totals.items():
                total["antecedent_queries"] += bool(positive)
                total["nil_gold"] += not positive
                total["missing_mentions"] += span not in observed
                if span not in observed:
                    total["candidate_misses"] += bool(positive)
                    continue
                ordered = sorted(scores, key=lambda v: (-v[method], v["span"]))
                ranks = [j + 1 for j, v in enumerate(ordered) if v["span"] in positive]
                total["candidate_misses"] += bool(positive) and not ranks
                total["rr"] += 1 / min(ranks) if ranks else 0
                total["top8"] += bool(ranks and min(ranks) <= 8)
                chosen = (
                    ordered[0]["span"]
                    if ordered and (method == "contextual" or ordered[0][method] > 0)
                    else None
                )
                total["top1"] += bool(positive and chosen in positive)
                total["nil_correct"] += (not positive) and chosen is None
        records.append(dict(id=row["id"], methods=totals, native_stats=native_stats))
    aggregate = {}
    for method in records[0]["methods"]:
        counts = {
            k: sum(r["methods"][method][k] for r in records)
            for k in records[0]["methods"][method]
        }
        aggregate[method] = dict(
            **counts,
            mrr=counts["rr"] / max(1, counts["antecedent_queries"]),
            recall_at_8=counts["top8"] / max(1, counts["antecedent_queries"]),
            nil_accuracy=counts["nil_correct"] / max(1, counts["nil_gold"]),
        )
    result = dict(
        status="POST_FINAL_DIAGNOSTIC",
        records=records,
        summary=aggregate,
        source="Actual full-arm native References, Hypotheses and active named role bindings; no oracle atoms",
        formula="Native graph score = shared observed role indicator + shared candidate concept indicator; fused = lexical + contextual cosine + .25 * graph. Fixed for this diagnostic; not tuned or used for selection.",
        universe="All unique gold occurrences; missing native spans and antecedents remain in denominators; 32 preceding observed candidates",
        target_forwards=0,
        primary_gates_changed=False,
    )
    save(output / "results.json", result)
    print(json.dumps(aggregate))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.runtime)
