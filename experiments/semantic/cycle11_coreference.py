"""Native no-link and gold-antecedent candidate oracles with bounded antecedents."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from perception.atom_lattice import occurrence, occurrence_atoms
from perception.atom_pipeline import AtomPipeline, seed_atoms
from perception.atomspace import AtomSpace, identity
from perception.composition import RoleLattice as RankedLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle9_evaluate import sets, prf
from .cycle11_common import cohort, message
from .cycle10_graphs import cluster_scores


def run(split, output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    extractor = RankedLattice()
    records = []
    for index, row in enumerate(cohort(split)):
        msg = message(row)
        gold = row["labels"]
        gold_spans, clusters, gold_pairs, _ = sets(gold)
        _, proposals, _, _ = extractor.extract(msg)
        automatic = sorted(
            {
                tuple(r["components"][0])
                for r in proposals
                if set(r["kinds"]) & {"ENTITY", "NOUN_PHRASE", "PROPN", "NOUN", "PRON"}
            }
        )
        for endpoint_mode, spans in [
            ("gold", sorted(gold_spans)),
            ("automatic", automatic),
        ]:
            for mode in ("no-link", "antecedent-oracle"):
                refs = {}
                links = []
                eligible = hits = 0
                for i, span in enumerate(spans):
                    candidates = spans[max(0, i - 32) : i]
                    positives = [
                        s
                        for s in spans[:i]
                        if clusters.get(s, set()) & clusters.get(span, set())
                    ]
                    supported = [
                        s
                        for s in candidates
                        if clusters.get(s, set()) & clusters.get(span, set())
                    ]
                    eligible += bool(positives)
                    hits += bool(supported)
                    refs[span] = (
                        refs[supported[-1]]
                        if mode == "antecedent-oracle" and supported
                        else identity("oracle-candidate-ref", msg.message_id, span)
                    )
                with AtomSpace(
                    output / (str(index) + "-" + endpoint_mode + "-" + mode), runtime
                ) as space:
                    space.apply("seed", seed_atoms())
                    AtomPipeline(space, extractor).run(msg, Budget(30, 1), 0)
                    atoms = []
                    for span, ref in refs.items():
                        r = occurrence(
                            msg,
                            [span],
                            ["GOLD_SPAN" if endpoint_mode == "gold" else "ENTITY"],
                        )
                        atoms.extend(occurrence_atoms(r, "explicit-candidate-oracle"))
                        atoms.extend(
                            [
                                ["Referent", ref, msg.conversation_id, ref, "ORACLE"],
                                [
                                    "Reference",
                                    r["id"],
                                    ref,
                                    "GOLD_ORACLE",
                                    msg.message_id,
                                ],
                            ]
                        )
                    # Reference anchors must be identical for reused oracle identities.
                    space.apply("candidate-oracle", atoms)
                    actual = {a[1]: a[2] for a in space.atoms("Reference")}
                    byspan = {
                        tuple(a[3][0]): actual[a[1]]
                        for a in space.atoms("Occurrence")
                        if a[1] in actual
                    }
                    pairs = {
                        tuple(sorted((a, b)))
                        for a, b in combinations(sorted(byspan), 2)
                        if byspan[a] == byspan[b]
                    }
                    metric = prf(pairs, gold_pairs)
                    clusters_metric = cluster_scores(space, gold)
                    records.append(
                        dict(
                            id=row["id"],
                            endpoints=endpoint_mode,
                            mode=mode,
                            metric=metric,
                            clusters=clusters_metric,
                            eligible_antecedents=eligible,
                            candidate_hits=hits,
                            gold_mentions=len(gold_spans),
                            observed_mentions=len(spans),
                            omitted_gold_mentions=len(gold_spans - set(spans)),
                            native_atoms=space.stats(),
                        )
                    )
    save(
        output / "results.json",
        dict(
            split=split,
            records=records,
            antecedent_bound=32,
            local_pretrained_resolver="See cycle11_learned_coref: separately admitted pinned FastCoref comparison",
            annotation_scope="Existing entity clusters, no independently annotated cross-turn/speaker correction sequences",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.split, a.output, a.runtime)
