"""Hash completed local evidence without publishing private contents."""

import os
from pathlib import Path
from .cycle17_common import ROOT, PUBLIC
from .cycle4_corpus import save
from .cycle8_corpus import sha


def main():
    private = {}
    excluded = {"B", "R1", "R2", "baseline", "fresh", "tmp"}
    for folder, dirs, files in os.walk(ROOT.resolve(), followlinks=False):
        base = Path(folder)
        dirs[:] = [
            d
            for d in dirs
            if not (base / d).is_symlink()
            and (base != ROOT.resolve() or d not in excluded)
        ]
        for name in files:
            path = base / name
            if path.is_symlink() or not path.is_file() or name == "publication.json":
                continue
            private[str(path.relative_to(ROOT.resolve()))] = dict(
                bytes=path.stat().st_size, sha256=sha(path)
            )
    public = {
        str(p): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(PUBLIC.glob("cycle-17-*"))
        if p.name != "cycle-17-artifacts.json"
    }
    for p in Path("experiments/semantic").glob("report_cycle17*.py"):
        public[str(p)] = dict(bytes=p.stat().st_size, sha256=sha(p))
    public["README.md"] = dict(
        bytes=Path("README.md").stat().st_size, sha256=sha("README.md")
    )
    save(
        PUBLIC / "cycle-17-artifacts.json",
        dict(
            freeze="4f4f2772a84f63aabdbef0b32e09732aedd0cda3",
            public=public,
            private=private,
            excluded="Detached source overlays are pinned by runtime/harness manifests; temporary test directories excluded; no symlink traversal. Post-push publication.json excluded to avoid a self-referential commit hash.",
            privacy="Only hashes and sizes of private journals, vectors, licensed assets and raw receipts are published; contents stay local.",
            reporting="Post-freeze report_cycle17 helpers inspect existing receipts and do not alter semantic/evaluator sources, expectations, selection or outcomes.",
        ),
    )
    print(len(public), len(private), sum(v["bytes"] for v in private.values()))


if __name__ == "__main__":
    main()
