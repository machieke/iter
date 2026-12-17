"""Fixed 48/54 exposed component controls; no new fits or source exclusions."""

import argparse
import json
import os
from pathlib import Path
from . import cycle16_components as previous
from .cycle18_common import ROOT, configuration, assert_frozen
from .cycle8_corpus import sha


def cohort(split):
    lock = json.loads(
        Path("docs/semantic-perception/cycle-15-data-lock.json").read_text()
    )
    root = Path(".semantic/cycle-14")
    corpus = root / "role-corpus.json"
    assert sha(corpus) == lock["reused_artifacts"][str(corpus)]
    rows = json.loads(corpus.read_text())["final" if split == "regression" else split]
    if split == "regression":
        assert_frozen()
        sealed = root / "role-final-labels.json"
        sealed.chmod(0o600)
        try:
            assert sha(sealed) == lock["reused_artifacts"][str(sealed)]
            labels = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
        rows = [dict(r, labels=labels[r["id"]]) for r in rows]
    return rows


def run(output, split, arms):
    os.environ.update(ITER_RUNTIME_V17="1", ITER_RUNTIME_V18="1")
    previous.ROOT, previous.cohort, previous.configuration = ROOT, cohort, configuration
    previous.run(output, split, arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="development")
    parser.add_argument("--arms", default="S17,S18")
    args = parser.parse_args()
    run(args.output, args.split, args.arms)
