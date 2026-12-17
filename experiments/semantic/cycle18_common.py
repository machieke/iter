"""Cycle 18 roots and separately pinned semantic/runtime comparisons."""

import json
from pathlib import Path
from .cycle14_runtime import configuration as previous_configuration
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-18")
PUBLIC = Path("docs/semantic-perception")
BASELINE = "dd64bfd911abd0a980b080f712ff104167f90775"


def configuration(root, profile="R18"):
    if str(profile).endswith(".json"):
        path = Path(profile)
    else:
        path = PUBLIC / (
            "cycle-18-profile-S18.json"
            if profile in {"S", "S18"}
            else "cycle-17-profile-S.json"
            if profile == "S17"
            else "cycle-16-profile-reference-composition.json"
        )
    cfg = previous_configuration(root, path.resolve())
    cfg.update(
        resource_root=str(ROOT.resolve()),
        encoder_output=str((ROOT / "runtime-views").resolve()),
    )
    return cfg


def source_hashes():
    paths = [
        *Path("perception").glob("*.py"),
        *Path("perception").glob("*.pl"),
        *Path("experiments/semantic").glob("cycle18*.py"),
        *Path("experiments/semantic").glob("cycle17*.py"),
        Path("tools/semantic_atoms.py"),
        Path("utils.py"),
        Path("utils.metta"),
        Path("iter.metta"),
        Path("transformations/semantic.py"),
        Path("tools/send.py"),
    ]
    return {str(p): sha(p) for p in paths}


def assert_frozen():
    import subprocess

    path = PUBLIC / "cycle-18-selection.json"
    assert subprocess.check_output(["git", "show", f"HEAD:{path}"]) == path.read_bytes()
    lock = json.loads(path.read_text())
    assert lock["source_hashes"] == source_hashes(), "Frozen implementation changed"
    for path, digest in lock["locked_files"].items():
        assert sha(path) == digest, path
    return lock
