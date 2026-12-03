"""Independent execution audit of frozen source, native concurrent deltas and packages."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from perception.atomspace import AtomSpace, canonical
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(output, runtime):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Immutable validation directory exists")
    output.mkdir(parents=True)
    selection = json.loads(
        Path("docs/semantic-perception/cycle-9-selection.json").read_text()
    )
    amendment_path = Path(
        "docs/semantic-perception/cycle-9-compatibility-amendment.json"
    )
    amendment = (
        json.loads(amendment_path.read_text()) if amendment_path.exists() else None
    )
    if (
        amendment
        and selection["source_hashes"][amendment["path"]] != amendment["old_sha256"]
    ):
        raise ValueError("Compatibility amendment does not match the frozen source")
    for path, expected in selection["source_hashes"].items():
        if amendment and path == amendment["path"]:
            expected = amendment["new_sha256"]
        if sha(path) != expected:
            raise ValueError("Frozen implementation changed: " + path)
    observed = []
    stop = threading.Event()
    with AtomSpace(output / "concurrent", runtime) as space:

        def watch():
            while not stop.wait(0.005):
                observed.append(space.stats()["atoms"])

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:

            def insert(i):
                concept = "concurrent:" + str(i)
                return space.apply(
                    "concurrent-delta:" + str(i),
                    [
                        [
                            "Concept",
                            concept,
                            "concept " + str(i),
                            "PROVISIONAL",
                            "concurrent",
                        ],
                        ["Alias", concept, "alias " + str(i)],
                        [
                            "Prior",
                            concept,
                            "fixture-cue",
                            "synthetic-concurrency-fixture",
                            "GIVEN",
                        ],
                    ],
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                inserted = list(pool.map(insert, range(16)))
            assert all(not x["replayed"] for x in inserted)
            assert space.stats() == dict(atoms=64, unique_atoms=64)
            snapshot = sorted(space.atoms(), key=canonical)
        finally:
            stop.set()
            thread.join()
    with AtomSpace(output / "concurrent", runtime) as space:
        assert sorted(space.atoms(), key=canonical) == snapshot
    assert all(n % 4 == 0 for n in observed), observed
    packages = {}
    for name in (
        "numpy",
        "scipy",
        "pytest",
        "spacy",
        "en_core_web_sm",
        "torch",
        "transformers",
        "tokenizers",
        "sentencepiece",
        "safetensors",
        "psutil",
        "scikit-learn",
        "matplotlib",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    system = subprocess.check_output(
        [
            "/usr/bin/python3",
            "-c",
            "import sys,importlib.metadata,json;print(json.dumps({'python':sys.version,'openai':importlib.metadata.version('openai')}))",
        ],
        text=True,
    )
    result = dict(
        status="PASS",
        git_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        frozen_implementation=selection["implementation_commit"],
        frozen_source_hashes_verified=len(selection["source_hashes"]),
        compatibility_amendment=amendment,
        concurrent_distinct_deltas=16,
        concurrent_threads=4,
        observed_native_atom_counts=observed,
        native_atomic_visibility=True,
        restart_exact=True,
        journal_sha256=sha(output / "concurrent/journal.jsonl"),
        platform=platform.platform(),
        python=sys.version,
        interpreter=sys.executable,
        packages=packages,
        system_agent=json.loads(system),
        swipl=subprocess.check_output(["swipl", "--version"], text=True).strip(),
        runtime_revision=subprocess.check_output(
            ["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True
        ).strip(),
        runtime_clean=not subprocess.check_output(
            ["git", "-C", str(runtime), "status", "--porcelain"], text=True
        ).strip(),
        validation_script_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    )
    save(output / "validation.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "git_revision",
                    "frozen_source_hashes_verified",
                    "concurrent_distinct_deltas",
                    "native_atomic_visibility",
                    "restart_exact",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    args = parser.parse_args()
    run(args.output, args.runtime)
