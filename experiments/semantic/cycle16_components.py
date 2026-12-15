"""Frozen-extraction controls and one nominated treatment on exposed sources."""

import argparse
import json
import time
from pathlib import Path

from perception.atomspace import AtomSpace, canonical
from perception.atom_pipeline import seed_atoms
from perception.integrated_profile import build_pipeline, publish_profile
from perception.lazy_encoder import LazyContextEncoder
from perception.native_answers import role_readback
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget
from .cycle14_runtime import RUNTIME
from .cycle14_oracles import gold_sets
from .cycle11_evaluate import aggregate
from .cycle9_evaluate import prf
from .cycle4_corpus import save
from .cycle16_common import ROOT, configuration, cohort, message

METRICS = ["trigger", "argument", "role", "grouping"]


def run(output, split, arms, limit=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "records").mkdir()
    data = cohort(split)
    data = data[:limit] if limit else data
    extractor = RegistrationLattice("high-recall", 512)
    encoder = LazyContextEncoder(
        ".semantic/cycle-4/models/1", ROOT / "component-views", ROOT, verification=True
    )
    records = []
    for index, row in enumerate(data):
        msg = message(row)
        doc, registered, _, _ = extractor.extract(msg)
        gold = gold_sets(row["labels"])
        for arm in arms.split(","):
            start = time.monotonic()
            before = encoder.forward_calls
            failure = None
            with AtomSpace(output / "stores" / f"{index}-{arm}", RUNTIME) as space:
                pipeline, profile = build_pipeline(space, configuration(output, arm))
                pipeline.encoder = encoder
                pipeline.extractor = extractor
                publish_profile(space, profile)
                space.apply("contextual-seeds-v1", seed_atoms())
                try:
                    pipeline.run(msg, Budget(180, 10000))
                except Exception as error:
                    failure = repr(error)
                actual = role_readback(space, msg, doc)
                proposals = space.atoms("Proposal")
                controls = dict(
                    selection=pipeline.selection(msg.message_id)[1],
                    bindings=sorted(
                        [p[3:] for p in proposals if p[2] == "IDENTITY_BINDING"],
                        key=canonical,
                    ),
                    relations=sorted(
                        [
                            p[3:]
                            for p in proposals
                            if p[2] in {"DOCUMENT_RELATION", "PREDICATE_ALTERNATIVES"}
                        ],
                        key=canonical,
                    ),
                )
                record = dict(
                    id=row["id"],
                    source=row["source"],
                    arm=arm,
                    profile=profile["id"],
                    **{k: prf(p, g) for k, p, g in zip(METRICS, actual, gold)},
                    native_predictions=[sorted(v, key=canonical) for v in actual],
                    controls=controls,
                    registered=len(registered),
                    failure=failure,
                    pending=len(pipeline.work(msg.message_id)),
                    seconds=time.monotonic() - start,
                    forwards=encoder.forward_calls - before,
                )
                records.append(record)
                save(output / "records" / f"{index}-{arm}.json", record)
                print(
                    json.dumps(
                        dict(
                            index=index,
                            arm=arm,
                            failure=failure,
                            seconds=record["seconds"],
                        )
                    ),
                    flush=True,
                )
    save(
        output / "results.json",
        dict(
            split=split,
            records=records,
            summary=aggregate(records, "arm", METRICS),
            forwards=encoder.forward_calls,
            tokens=encoder.tokens,
            cohort_status="EXPOSED_DEVELOPMENT_OR_REGRESSION",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--split", default="development")
    p.add_argument("--arms", default="reference,learned,reference-composition")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.output, a.split, a.arms, a.limit)
