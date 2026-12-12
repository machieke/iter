"""Cache exact learned evidence before native, matched-universe comparisons."""

import argparse
import json
from pathlib import Path

from perception.learned_coreference import FastCorefEvidence
from perception.registration_lattice import RegistrationLattice
from .cycle4_corpus import save
from .cycle13_common import ROOT, cohort, message


def run(split, output, limit=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selection = json.loads(
        Path(
            "docs/semantic-perception/cycle-13-registration-selection.json"
        ).read_text()
    )
    extractor = RegistrationLattice(selection["policy"], selection["cap"])
    resolver = FastCorefEvidence(
        ".semantic/cycle-7/observation-models/biu-nlp--f-coref", ROOT
    )
    records = []
    rows = cohort(split)
    if limit is not None:
        rows = rows[:limit]
    for i, row in enumerate(rows):
        m = message(row)
        _, registered, _, _ = extractor.extract(m)
        try:
            links, detail = resolver.predict(m, registered)
            failure = None
        except Exception as error:
            links = {}
            detail = {}
            failure = type(error).__name__ + ": " + str(error)
        r = dict(id=row["id"], links=links, detail=detail, failure=failure)
        records.append(r)
        save(output / f"{i}.json", r)
        print(json.dumps(dict(completed=i + 1, failure=failure)), flush=True)
    save(
        output / "results.json",
        dict(
            split=split,
            records=records,
            forward_calls=len(resolver.forward_receipts),
            forwards=resolver.forward_receipts,
            contract=resolver.contract,
            scope="Mapped to automatic registration universe; no model-only mentions silently added",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.split, a.output, a.limit)
