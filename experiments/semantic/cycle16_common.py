"""Cycle16 fixed resources, profiles and exposed component cohorts."""

import json
from pathlib import Path

from .cycle14_runtime import configuration as previous_configuration
from .cycle15_common import message as message
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-16")
PUBLIC = Path("docs/semantic-perception")
BASELINE = "a9805eca106dda3084c72d8672069e14e176e815"


def configuration(root, profile="reference"):
    path = (
        Path(profile)
        if str(profile).endswith(".json")
        else PUBLIC / f"cycle-16-profile-{profile}.json"
    )
    cfg = previous_configuration(root, path.resolve())
    cfg.update(
        resource_root=str(ROOT.resolve()),
        encoder_output=str((ROOT / "runtime-views").resolve()),
    )
    return cfg


def cohort(split):
    lock = json.loads((PUBLIC / "cycle-15-data-lock.json").read_text())
    old = Path(".semantic/cycle-14")
    path = old / "role-corpus.json"
    assert sha(path) == lock["reused_artifacts"][str(path)]
    rows = json.loads(path.read_text())["final" if split == "regression" else split]
    if split == "regression":
        assert_frozen()
        import subprocess

        selection = PUBLIC / "cycle-16-selection.json"
        assert (
            subprocess.check_output(["git", "show", f"HEAD:{selection}"])
            == selection.read_bytes()
        )
        for name, value in json.loads(selection.read_text())["source_hashes"].items():
            assert sha(name) == value, "Frozen semantic source changed"
        sealed = old / "role-final-labels.json"
        sealed.chmod(0o600)
        try:
            assert sha(sealed) == lock["reused_artifacts"][str(sealed)]
            labels = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
        rows = [dict(r, labels=labels[r["id"]]) for r in rows]
    return rows


def source_hashes():
    paths = [
        *Path("perception").glob("*.py"),
        *Path("experiments/semantic").glob("cycle16*.py"),
        Path("tools/semantic_atoms.py"),
        Path("iter.metta"),
        Path("utils.metta"),
    ]
    return {str(p): sha(p) for p in paths}


def assert_frozen():
    import subprocess

    path = PUBLIC / "cycle-16-selection.json"
    assert subprocess.check_output(["git", "show", f"HEAD:{path}"]) == path.read_bytes()
    lock = json.loads(path.read_text())
    assert lock["source_hashes"] == source_hashes(), "Frozen implementation changed"
    for name, value in lock["locked_files"].items():
        assert sha(name) == value, "Frozen profile/fixture/schedule changed: " + name
    return lock
