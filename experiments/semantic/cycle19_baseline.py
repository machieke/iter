"""Bounded observation of the exact old withdrawal path in a detached checkout."""

import argparse
import json
import os
import sys
import time
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--accumulated", action="store_true")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired:
        root = Path(args.output).resolve()
        root.mkdir(exist_ok=False)
        statuses = []
        for name in ["fresh", "accumulated"]:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--output",
                str(root / name),
            ]
            if name == "accumulated":
                command.append("--accumulated")
            statuses.append(subprocess.run(command).returncode)
        (root / "paired-outcomes.json").write_text(json.dumps(statuses) + "\n")
        raise SystemExit(any(statuses))
    # This observer is invoked by absolute path with the old checkout as cwd.
    # All production/evaluator imports and worker subprocesses use that checkout.
    sys.path.insert(0, os.getcwd())
    from experiments.semantic import cycle18_worker as worker
    from perception.atomspace import AtomSpace

    output = Path(args.output).resolve()
    trace = output.with_suffix(".native-operations.jsonl")
    original_request, original_apply = AtomSpace._request, AtomSpace.apply

    def observe(kind, function, self, *a, **kw):
        began = time.monotonic()
        error = None
        try:
            return function(self, *a, **kw)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            request = a[0] if kind == "request" else {}
            record = dict(
                phase=kind,
                started=began,
                seconds=time.monotonic() - began,
                operation=request.get("op"),
                transaction=request.get("id")
                if kind == "request"
                else a[0]
                if a
                else kw.get("delta_id"),
                add=len(request.get("add", []))
                if kind == "request"
                else len(a[1])
                if len(a) > 1
                else len(kw.get("add", [])),
                remove=len(request.get("remove", []))
                if kind == "request"
                else len(a[2])
                if len(a) > 2
                else len(kw.get("remove", [])),
                error=error,
            )
            with trace.open("a") as stream:
                stream.write(json.dumps(record) + "\n")

    AtomSpace._request = lambda self, *a, **kw: observe(
        "request", original_request, self, *a, **kw
    )
    AtomSpace.apply = lambda self, *a, **kw: observe(
        "apply_total", original_apply, self, *a, **kw
    )
    ordered = worker.ordered_expectations

    def through_target(cases):
        limited = []
        for case in ordered(cases):
            case = dict(case, messages=list(case["messages"]))
            limited.append(case)
            if case["name"] == "variant-original-withdrawal":
                case["messages"] = case["messages"][:4]
                break
        return limited

    worker.ordered_expectations = through_target
    error = None
    try:
        worker.run(
            output,
            "S18",
            None if args.accumulated else "variant-original-withdrawal",
            "exposed",
        )
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        result = output / "results.json"
        records = (
            json.loads(result.read_text()).get("records", []) if result.exists() else []
        )
        receipt = dict(
            accumulated=args.accumulated,
            expected_checkpoints=38 if args.accumulated else 4,
            completed_checkpoints=len(records),
            correct_checkpoints=sum(r["native_check"]["correct"] for r in records),
            faithful_checkpoints=sum(r["delivery_fidelity"] for r in records),
            error=error,
            native_operation_trace=str(trace),
            observation_only=True,
            timeout_change=False,
        )
        output.with_suffix(".diagnostic.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
