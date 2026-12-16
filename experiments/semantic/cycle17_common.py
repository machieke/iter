"""Cycle 17 resources and immutable comparisons; no implicit historical relabeling."""

import json
from pathlib import Path
from .cycle14_runtime import configuration as previous_configuration
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-17")
PUBLIC = Path("docs/semantic-perception")
BASELINE = "b689a644f3d8c4fbc81f84c0718304e6ce550924"
PROFILE = "executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196"


def configuration(root, profile="R"):
    path = (
        Path(profile)
        if str(profile).endswith(".json")
        else PUBLIC
        / (
            "cycle-17-profile-S.json"
            if profile == "S"
            else "cycle-16-profile-reference-composition.json"
        )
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
        *Path("experiments/semantic").glob("cycle17*.py"),
        Path("tools/semantic_atoms.py"),
        Path("utils.py"),
        Path("utils.metta"),
        Path("iter.metta"),
    ]
    return {str(p): sha(p) for p in paths}


def assert_frozen():
    import subprocess

    path = PUBLIC / "cycle-17-selection.json"
    assert subprocess.check_output(["git", "show", f"HEAD:{path}"]) == path.read_bytes()
    lock = json.loads(path.read_text())
    assert lock["source_hashes"] == source_hashes(), "Frozen implementation changed"
    for path, expected in lock["locked_files"].items():
        assert sha(path) == expected, path
    return lock


def cohort(split):
    lock = json.loads((PUBLIC / "cycle-15-data-lock.json").read_text())
    old = Path(".semantic/cycle-14")
    path = old / "role-corpus.json"
    assert sha(path) == lock["reused_artifacts"][str(path)]
    rows = json.loads(path.read_text())["final" if split == "regression" else split]
    if split == "regression":
        assert_frozen()
        sealed = old / "role-final-labels.json"
        sealed.chmod(0o600)
        try:
            assert sha(sealed) == lock["reused_artifacts"][str(sealed)]
            labels = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
        rows = [dict(r, labels=labels[r["id"]]) for r in rows]
    return rows
