"""Generate the final artifact manifest after reports and receipts stabilize."""

import os
from pathlib import Path
from .cycle18_common import ROOT, PUBLIC, assert_frozen
from .cycle18_report import read
from .cycle4_corpus import save
from .cycle8_corpus import sha


def item(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def main():
    assert_frozen()
    private = {}
    excluded = {"R17", "R18-v1", "R18-v2", "fresh", "tmp"}
    root = ROOT.resolve()
    for folder, dirs, files in os.walk(root, followlinks=False):
        base = Path(folder)
        dirs[:] = [
            d
            for d in dirs
            if not (base / d).is_symlink() and (base != root or d not in excluded)
        ]
        for name in files:
            path = base / name
            if path.is_symlink() or not path.is_file() or name == "publication.json":
                continue
            private[str(path.relative_to(root))] = item(path)
    paths = [
        *PUBLIC.glob("cycle-18-*"),
        *Path("experiments/semantic").glob("cycle18*.py"),
        *Path("experiments/semantic").glob("report_cycle18*.py"),
        Path("tests/test_semantic_cycle18.py"),
        Path("iter-cycle-18-codex-instructions.md"),
        Path("README.md"),
    ]
    public = {str(p): item(p) for p in paths if p.name != "cycle-18-artifacts.json"}
    save(
        PUBLIC / "cycle-18-artifacts.json",
        dict(
            evaluation_freeze=read(ROOT / "acceptance-lock-receipt.json"),
            public=public,
            private=private,
            excluded="Manifest itself; detached source checkouts and temporary test directories; symlink targets; private post-push publication.json. Runtime/evaluator locks separately pin checkout sources.",
            privacy="Only hashes and sizes of private journals, vectors, licensed inputs and raw receipts are published. Their contents remain local.",
        ),
    )
    print(
        dict(
            public_files=len(public),
            private_files=len(private),
            private_bytes=sum(v["bytes"] for v in private.values()),
        )
    )


if __name__ == "__main__":
    main()
