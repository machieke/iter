"""Hash completed Cycle 16 artifacts without publishing their private contents."""

import os
from pathlib import Path

from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha
from experiments.semantic.cycle16_common import assert_frozen


def main():
    lock = assert_frozen()
    public = Path("docs/semantic-perception")
    root = Path(".semantic/cycle-16")
    destination = public / "cycle-16-artifacts.json"
    public_paths = {
        *public.glob("cycle-16-*"),
        *Path("experiments/semantic").glob("report_cycle16*.py"),
        *(Path(p) for p in lock["source_hashes"]),
        Path("tests/test_semantic_cycle16.py"),
    } - {destination}
    private_paths = []
    for directory, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(
            name
            for name in directories
            if name != "__pycache__"
            and not (Path(directory) / name).is_symlink()
            and not (
                Path(directory) == root and name in {"baseline", "verified", "tmp"}
            )
        )
        for name in sorted(files):
            path = Path(directory) / name
            if (
                path.is_file()
                and not path.is_symlink()
                and path.suffix not in {".pyc", ".lock"}
                and path != root / "publication.json"
            ):
                private_paths.append(path)

    def records(paths):
        return {
            str(path): {"bytes": path.stat().st_size, "sha256": sha(path)}
            for path in sorted(paths)
        }

    save(
        destination,
        dict(
            semantic_revision="bfe949ca3a81febcc611a8d0fd320fff3ee2e715",
            frozen_sources_unchanged=True,
            public=records(public_paths),
            private=records(private_paths),
            exclusions="This manifest and the post-push publication receipt avoid self-reference. Detached checkouts, temporary files, symlinks, bytecode and lock files are excluded. Shared assets retain their separate immutable locks.",
            private_policy="Only paths, byte counts and hashes are public. Private/licensed text, weights, vectors and journals remain outside Git.",
        ),
    )
    print(
        f"Manifest: {len(public_paths)} public and {len(private_paths)} private artifacts"
    )


if __name__ == "__main__":
    main()
