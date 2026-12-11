"""Post-lock authored sense probes; frozen code and research selection unchanged."""

import argparse
import json
from pathlib import Path

from perception.atom_pipeline import seed_atoms
from perception.atomspace import AtomSpace
from perception.composition import CompositionalPipeline, RoleLattice, native_frames
from perception.contracts import Message
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(output, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock = json.loads(
        Path("docs/semantic-perception/cycle-11-selection.json").read_text()
    )
    for path, expected in lock["source_hashes"].items():
        assert sha(path) == expected, path
    cases = [
        ("repeat", "The mechanic calibrated the engine.", "sense"),
        ("repeat", "The mechanic calibrated the engine.", "sense"),
        ("passive", "The engine was calibrated by the mechanic.", "sense"),
        ("synonym", "The mechanic tuned the engine.", "sense"),
        ("role_reversal", "The engine calibrated the mechanic.", "sense"),
        ("homonym_aircraft", "The pilot banked the aircraft.", "sense"),
        ("homonym_money", "The teller banked the money.", "sense"),
        ("different_context", "The mechanic calibrated the engine.", "other"),
    ]
    records = {}
    extractor = RoleLattice()
    for policy in ["none", "always", "alias", "contextual"]:
        with AtomSpace(output / policy, runtime) as space:
            space.apply("seed", seed_atoms())
            pipeline = CompositionalPipeline(space, extractor, discovery=policy)
            rows = []
            for i, (name, text, context) in enumerate(cases):
                msg = Message(
                    str(i),
                    "authored-probe",
                    "alice",
                    f"2026-12-11T00:00:{i:02}Z",
                    text,
                    context,
                )
                pipeline.run(msg, Budget(60, 5))
                frames = [
                    r
                    for r in native_frames(space, context)
                    if r["assertion"][2] == str(i)
                ]
                rows.append(dict(case=name, text=text, context=context, frames=frames))

            def pred(i):
                return (
                    rows[i]["frames"][0]["expression"][1] if rows[i]["frames"] else None
                )

            ids = [f["frame"][0] for r in rows for f in r["frames"]]
            assert len(ids) == len(set(ids))
            records[policy] = dict(
                records=rows,
                repeated_type_equal=pred(0) == pred(1),
                passive_type_equal=pred(0) == pred(2),
                synonym_type_equal=pred(0) == pred(3),
                homonym_type_equal=pred(5) == pred(6),
                cross_context_type_equal=pred(0) == pred(7),
                distinct_event_occurrences=len(ids),
                permanent_promotions=0,
            )
    save(
        output / "results.json",
        dict(
            scope="Authored post-lock diagnostic; no independent predicate identity gold, no final tuning, no changes to frozen code",
            records=records,
            interpretation="Alias and contextual predicate modes share lexical lemma/role/discourse signature. Same-signature homonyms can collide and unknown synonyms remain separate; this is a measured limitation of provisional type reuse, not a population identity score.",
        ),
    )
    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk != "records"}
                for k, v in records.items()
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.runtime)
