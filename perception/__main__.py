"""CLI: python -m perception --help"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .contracts import Message, now, record, uid
from .integration import config_path, load_config
from .storage import SQLiteStore


def main():
    parser = argparse.ArgumentParser(description="Optional Iter semantic perception")
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker", help="Run the persistent worker")
    worker.add_argument("--config", required=True)
    worker.add_argument(
        "--once", action="store_true", help="Process at most one queued message"
    )
    ingest = commands.add_parser(
        "ingest", help="Queue a source message without calling the agent LLM"
    )
    ingest.add_argument("--config", required=True)
    ingest.add_argument("--channel", default="cli")
    ingest.add_argument("--source", default="cli:unspecified")
    ingest.add_argument("--conversation", default="iter-default")
    ingest.add_argument("--message-id")
    ingest.add_argument(
        "--repeats-message-id",
        help="Explicit replay provenance; text must match the source message",
    )
    ingest.add_argument("text")
    status = commands.add_parser(
        "inspect", help="Read queue status and latest hypotheses"
    )
    status.add_argument("--config", required=True)
    status.add_argument("--conversation", default="iter-default")
    alignment = commands.add_parser(
        "align", help="Fit and register a transformation from paired NPZ arrays x/y"
    )
    alignment.add_argument("dataset")
    alignment.add_argument("--source-space", required=True)
    alignment.add_argument("--target-space", required=True)
    alignment.add_argument("--registry", required=True)
    alignment.add_argument("--centered", action="store_true")
    alignment.add_argument("--scaling", action="store_true")
    alignment.add_argument("--proper-rotation", action="store_true")
    alignment.add_argument("--ridge", type=float)
    calibration = commands.add_parser(
        "calibrate", help="Fit log-linear weights on a separate calibration JSON file"
    )
    calibration.add_argument("examples")
    calibration.add_argument("--features", nargs="+", required=True)
    calibration.add_argument("--domain", required=True)
    calibration.add_argument("--output", required=True)
    calibration.add_argument(
        "--standardize",
        action="store_true",
        help="Fit a version-2 standardized regularized calibrator",
    )
    calibration.add_argument("--regularization", type=float, default=0.1)
    calibration.add_argument(
        "--feature-schema", choices=["legacy-v1", "relative-v1"], default="legacy-v1"
    )
    calibration.add_argument(
        "--training-ids", help="JSON array of alignment/training IDs to reject overlap"
    )
    args = parser.parse_args()
    if args.command == "worker":
        from .worker import run_worker

        asyncio.run(run_worker(args.config, args.once))
    elif args.command in {"ingest", "inspect"}:
        config = load_config(args.config)
        store = SQLiteStore(config_path(config, "database", ".semantic/state.sqlite3"))
        try:
            if args.command == "ingest":
                message = Message(
                    args.message_id or uid("message"),
                    args.channel,
                    args.source,
                    now(),
                    args.text,
                    args.conversation,
                    {
                        "ingestion": "explicit-cli",
                        **(
                            {"repeats_message_id": args.repeats_message_id}
                            if args.repeats_message_id
                            else {}
                        ),
                    },
                )
                if config.get("atomspace", {}).get("cycle14"):
                    from .integrated_runtime import enqueue

                    print(json.dumps(enqueue(config, message)))
                else:
                    store.enqueue(message)
                    print(message.message_id)
            else:
                print(
                    json.dumps(
                        {
                            "jobs": store.status(),
                            "updates": store.latest(args.conversation),
                        },
                        indent=2,
                    )
                )
        finally:
            store.close()
    elif args.command == "align":
        import numpy as np

        from .alignment import TransformationRegistry, fit_alignment

        with np.load(args.dataset, allow_pickle=False) as data:
            transform = fit_alignment(
                data["x"],
                data["y"],
                args.source_space,
                args.target_space,
                centered=args.centered,
                scaling=args.scaling,
                proper_rotation=args.proper_rotation,
                ridge=args.ridge,
            )
        print(TransformationRegistry(args.registry).register(transform))
    elif args.command == "calibrate":
        from .calibration import (
            fit_calibrator,
            fit_regularized_calibrator,
            relative_features,
        )

        examples = json.loads(Path(args.examples).read_text())
        training_ids = (
            json.loads(Path(args.training_ids).read_text()) if args.training_ids else []
        )
        if args.feature_schema == "relative-v1":
            if not args.standardize:
                parser.error("--feature-schema relative-v1 requires --standardize")
            examples = [
                dict(row, candidates=relative_features(row["candidates"]))
                for row in examples
            ]
        if args.standardize:
            artifact = fit_regularized_calibrator(
                examples,
                args.features,
                training_ids=training_ids,
                domain=args.domain,
                regularization=args.regularization,
                feature_schema=args.feature_schema,
            )
        else:
            artifact = fit_calibrator(
                examples, args.features, training_ids=training_ids, domain=args.domain
            )
        Path(args.output).write_text(json.dumps(record(artifact), indent=2) + "\n")


if __name__ == "__main__":
    main()
