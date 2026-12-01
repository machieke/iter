"""Exercise the generated cycle-2 configuration through the persistent native worker."""

import argparse
import asyncio
import json
from pathlib import Path

from perception.contracts import Message
from perception.integration import config_path, load_config
from perception.storage import SQLiteStore
from perception.worker import run_worker

from .progressive_corpus import build_progressive_corpus


async def verify(config_file, output_file):
    config = load_config(config_file)
    store = SQLiteStore(config_path(config, "database"))
    rows, _ = build_progressive_corpus()
    selected = [
        r
        for r in rows
        if r["sequence_id"] == "palm:1"
        and r["stage"] in {"ambiguous", "first_clue", "additional_clue", "repeat"}
    ]
    for row in selected:
        store.enqueue(Message(**row["messages"][-1]))
    expected = {r["messages"][-1]["message_id"] for r in selected}
    task = asyncio.create_task(run_worker(config_file))
    try:

        async def await_results():
            while True:
                if task.done():
                    await task
                    raise RuntimeError(
                        "Worker exited before completing the demonstration"
                    )
                updates = store.latest("palm:1", 4)
                if {
                    u["message_id"] for u in updates if u["stage"] == "complete"
                } == expected:
                    return updates
                if store.status().get("failed"):
                    raise RuntimeError(
                        "A worker job failed; inspect the local experiment database"
                    )
                await asyncio.sleep(0.05)

        updates = await asyncio.wait_for(await_results(), timeout=120)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        store.close()
    observations = []
    for update in updates:
        target_ids = {
            s["span_id"]
            for s in update["spans"]
            if s["message_id"] == "palm:1:mention"
            and s["span_type"] == "CONCEPT"
            and s["surface_form"] == "palm"
        }
        hypotheses = [h for h in update["hypotheses"] if h["span_id"] in target_ids]
        if len(hypotheses) != 3:
            raise RuntimeError(
                "Expected two competing concepts and the unknown alternative"
            )
        observations.append(
            {
                "message_id": update["message_id"],
                "probabilities": {
                    h["candidate_concept_id"]: h["probability"] for h in hypotheses
                },
                "evidence_confidence": [h["evidence_confidence"] for h in hypotheses],
                "diagnostics": update["diagnostics"],
            }
        )
    drift = max(
        abs(observations[-1]["probabilities"][c] - observations[-2]["probabilities"][c])
        for c in observations[-1]["probabilities"]
    )
    if drift > 1e-12:
        raise AssertionError(
            "An explicit replay changed the original mention's posterior"
        )
    report = {
        "scope": "native worker integration verification using already evaluated fixtures",
        "configuration": str(config_file),
        "updates": observations,
        "maximum_replay_drift": drift,
    }
    Path(output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": output_file,
                "processed": len(observations),
                "maximum_replay_drift": drift,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=".semantic/cycle-2/runtime.json")
    parser.add_argument("--output", default=".semantic/cycle-2/worker-report.json")
    args = parser.parse_args()
    asyncio.run(verify(args.config, args.output))
