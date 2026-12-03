"""Run required checks in a fresh checkout with explicit reused dependencies."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_resources import run


def main(root):
    root = Path(root).resolve()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    if dirty:
        raise ValueError("Fresh checkout must start clean")
    report = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkout=str(Path.cwd()),
        source_tree_clean_before=True,
        reused_environment=True,
        reused_source_archives=True,
        reused_pinned_weights=True,
        independent_replication_claimed=False,
        checks={},
    )
    commands = {
        "fresh-tests": [".venv-semantic/bin/python", "-m", "pytest", "-q"],
        "fresh-selected-refits": [
            ".venv-semantic/bin/python",
            "-m",
            "experiments.semantic.cycle8_reproduce",
            "fits",
            "--output",
            str(root / "fresh-refits.json"),
        ],
        "fresh-corpus-rebuild": [
            ".venv-semantic/bin/python",
            "-m",
            "experiments.semantic.cycle8_reproduce",
            "corpus",
            "--output",
            str(root / "fresh-corpus.json"),
        ],
    }
    for name, command in commands.items():
        path = root / "jobs" / (name + ".json")
        if not path.exists():
            run(root, name, command, False, 1800)
        receipt = json.loads(path.read_text())
        if receipt["status"] != "COMPLETED":
            raise RuntimeError("Immutable failed validation stage: " + name)
        report["checks"][name] = receipt
        if name == "fresh-tests":
            match = re.search(
                r"(\d+) passed in ([\d.]+)s",
                (root / "jobs" / (name + ".log")).read_text(),
            )
            if not match:
                raise ValueError("Full test count missing")
            report["tests"] = dict(passed=int(match[1]), seconds=float(match[2]))
    report["source_tree_clean_after"] = not bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    if not report["source_tree_clean_after"]:
        raise ValueError("Reproduction changed tracked source artifacts")
    report["status"] = "PASS"
    save(root / "fresh-validation.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-8")
    main(p.parse_args().root)
