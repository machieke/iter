"""Resume fixed matrix cells after supervisor failure; retain original attempts."""

import argparse
import json
import time
from pathlib import Path
from .cycle14_agent import run
from .cycle14_runtime import REPO
from .cycle4_corpus import save


def resume(original, output):
    original, out = Path(original), Path(output)
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads(
        (REPO / "docs/semantic-perception/cycle-14-runtime-lock.json").read_text()
    )
    complete = json.loads((original / "progress.json").read_text())["records"]
    assert [r["cell"] for r in complete] == lock["order"][: len(complete)]
    save(
        out / "recovery-contract.json",
        dict(
            frozen_semantic_revision="99c49f0a036cf2b516ab267a0c027b57882d8ce4",
            original=str(original),
            complete_cells=len(complete),
            remaining=lock["order"][len(complete) :],
            scope="Retry interrupted cell and execute previously unstarted cells, in original order with unchanged profile/load/deadlines. Original interrupted trial remains a failed attempt; recovered results cannot establish an all-attempt progress pass.",
        ),
    )
    records = []
    began = time.monotonic()
    for cell in lock["order"][len(complete) :]:
        start = time.monotonic()
        try:
            result = run(
                out / cell["id"],
                cell["load"],
                cell["warm"],
                cell["scenario"],
                batch_seconds=lock["batch_seconds"],
            )
        except Exception as error:
            result = dict(
                status="FAILED_EXECUTION",
                error=f"{type(error).__name__}: {error}",
                seconds=time.monotonic() - start,
                **cell,
            )
            save(out / (cell["id"] + "-failure.json"), result)
        records.append(dict(cell=cell, result=result))
        save(
            out / "progress.json",
            dict(records=records, remaining=24 - len(complete) - len(records)),
        )
        print(
            json.dumps(
                dict(cell=cell["id"], status=result["status"], completed=len(records))
            ),
            flush=True,
        )
    save(
        out / "results.json",
        dict(records=records, makespan_seconds=time.monotonic() - began),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    resume(args.original, args.output)
