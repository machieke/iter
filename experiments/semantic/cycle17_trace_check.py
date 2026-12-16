"""One bounded interleaved tracing-overhead diagnostic, without neural work."""

import argparse
import os
import statistics
import threading
import time
from pathlib import Path
from perception.atomspace import AtomSpace, variable as V
from perception.atom_service import AtomServer, AtomClient
from .cycle14_runtime import RUNTIME, semantic
from .cycle4_corpus import save


def run(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    results = []
    with AtomSpace(out / "native", RUNTIME) as space:
        space.apply("trace-fixture", [["Active", f"candidate-{i}"] for i in range(16)])
        before = semantic(space.atoms())
        with AtomServer(out / "atoms.sock", space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = AtomClient(out / "atoms.sock")
                for enabled in [False, True, True, False]:
                    if enabled:
                        os.environ["ITER_NATIVE_TRACE"] = str(out / "trace.jsonl")
                    else:
                        os.environ.pop("ITER_NATIVE_TRACE", None)
                    start = time.monotonic()
                    for i in range(100):
                        assert len(client.query(["Active", V("v")], V("v"), 16)) == 16
                    results.append(
                        dict(
                            enabled=enabled,
                            queries=100,
                            seconds=time.monotonic() - start,
                        )
                    )
            finally:
                server.shutdown()
                thread.join()
        assert before == semantic(space.atoms())
    means = {
        str(v): statistics.mean(r["seconds"] for r in results if r["enabled"] == v)
        for v in [False, True]
    }
    save(
        out / "results.json",
        dict(
            status="PASS",
            semantic_equal=True,
            results=results,
            means=means,
            trace_overhead_ratio=means["True"] / means["False"] - 1,
            scope="100-query local native workload, ABBA within one process; no inference or helper import; not extrapolated to full warmup",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    run(p.parse_args().output)
