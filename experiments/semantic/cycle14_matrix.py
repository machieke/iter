"""Execute every locked actual-main cell; retain all failures and terminal receipts."""

import argparse
import json
import time
from pathlib import Path
from .cycle14_agent import run
from .cycle14_runtime import REPO
from .cycle4_corpus import save


def matrix(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads(
        (REPO / "docs/semantic-perception/cycle-14-runtime-lock.json").read_text()
    )
    began = time.monotonic()
    records = []
    for cell in lock["order"]:
        name = cell["id"]
        start = time.monotonic()
        try:
            result = run(
                out / name,
                cell["load"],
                cell["warm"],
                cell["scenario"],
                batch_seconds=lock["batch_seconds"],
            )
        except Exception as error:
            result = dict(
                status="FAILED_EXECUTION",
                error=type(error).__name__ + ": " + str(error),
                seconds=time.monotonic() - start,
                **cell,
            )
            save(out / (name + "-failure.json"), result)
        records.append(dict(cell=cell, result=result))
        save(
            out / "progress.json",
            dict(records=records, remaining=len(lock["order"]) - len(records)),
        )
        print(
            json.dumps(
                dict(
                    cell=name,
                    status=result["status"],
                    completed=len(records),
                    seconds=result["seconds"],
                )
            ),
            flush=True,
        )
    save(
        out / "results.json",
        dict(
            records=records,
            makespan_seconds=time.monotonic() - began,
            status="PASS"
            if all(r["result"]["status"] == "PASS" for r in records)
            else "FAIL",
            scope="All preregistered actual-main fixture attempts, one trial at a time; limited engineered workload, not production tail estimates",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    matrix(a.output)
