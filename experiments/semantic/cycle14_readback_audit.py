"""Post-freeze diagnostics; never replace frozen automatic/oracle scores.

Reopen the development gold-serialization journals and read all Participants.
The legacy score adapter chooses one nearest head without EVENT_FRAME metadata.
This audit distinguishes that adapter projection from actual native data loss.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from perception.atom_pipeline import AtomPipeline
from perception.atomspace import AtomSpace
from .cycle14_common import ROOT, cohort, message
from .cycle14_oracles import gold_sets
from .cycle14_runtime import RUNTIME
from .cycle4_corpus import save
from .cycle9_evaluate import prf


def run(output):
    original = json.loads(
        (ROOT / "role-oracles-serialization-repair/results.json").read_text()
    )
    old = {r["id"]: r for r in original["records"] if r["arm"] == "serialized-gold"}
    records = []
    for index, row in enumerate(cohort("development", dataset="role")):
        msg = message(row)
        with AtomSpace(
            ROOT
            / "role-oracles-serialization-repair/stores"
            / f"{index}-serialized-gold",
            RUNTIME,
        ) as space:
            occurrences = {a[1]: a for a in space.atoms("Occurrence")}
            evidence = {a[1]: a for a in space.atoms("Evidence")}
            refs = defaultdict(set)
            for a in space.atoms("Reference"):
                refs[a[2]].add(tuple(occurrences[a[1]][3][0]))
            actual = [set(), set(), set(), set()]
            collapsed = []
            for claim in AtomPipeline(space).current_claims(msg.conversation_id):
                trigger = tuple(occurrences[evidence[claim["evidence"]][3]][3][0])
                actual[0].add(trigger)
                arguments = []
                for _, name, value in claim["expression"][2:]:
                    if name == "event":
                        continue
                    assert name.startswith("external:")
                    label = name.split(":", 1)[1]
                    participants = value[1:] if isinstance(value, list) else [value]
                    spans = {s for ref in participants for s in refs[ref]}
                    if len(spans) > 1:
                        collapsed.append(
                            dict(trigger=trigger, role=label, heads=sorted(spans))
                        )
                    for span in spans:
                        actual[1].add((trigger, span))
                        actual[2].add((trigger, span, label))
                        arguments.append((span, label))
                actual[3].add((trigger, tuple(sorted(arguments))))
            expected = gold_sets(row["labels"])
            assert actual == list(expected), row["id"]
            records.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    exact_all_participants=True,
                    metrics={
                        k: prf(p, g)
                        for k, p, g in zip(
                            ["trigger", "argument", "role", "grouping"],
                            actual,
                            expected,
                        )
                    },
                    legacy_adapter_loss=old[row["id"]]["loss_ledger"],
                    repeated_roles=collapsed,
                    unsupported_head_spans=old[row["id"]]["unsupported_head_spans"],
                )
            )
    save(
        Path(output),
        dict(
            status="PASS",
            documents=len(records),
            records=records,
            frozen_scores_unchanged=True,
            scope="Post-freeze development-only diagnostic. Native Participants retain all gold heads. Legacy readback without EVENT_FRAME metadata collapses repeated roles to one nearest head. All original 234 argument/role denominators and frozen automatic scores remain unchanged; this is not a learned improvement.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    run(parser.parse_args().output)
