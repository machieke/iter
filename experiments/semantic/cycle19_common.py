"""Cycle 19 exact comparison identities and cumulative evidence root."""

import json
from pathlib import Path
from .cycle14_runtime import configuration as previous_configuration
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-19")
PUBLIC = Path("docs/semantic-perception")
BASELINE = "d95d88c130f97dd83752f21feb8854f7f35b5b5f"
R18_FREEZE = "c168f167c8e229e222ea2f87c477fd0002346336"


def configuration(root, profile="R19"):
    path = (
        Path(profile)
        if str(profile).endswith(".json")
        else PUBLIC
        / {
            "S19": "cycle-19-profile-S19.json",
            "S18": "cycle-18-profile-S18.json",
        }.get(profile, "cycle-16-profile-reference-composition.json")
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
        *Path("experiments/semantic").glob("cycle19*.py"),
        *Path("experiments/semantic").glob("cycle18*.py"),
        *Path("experiments/semantic").glob("cycle17*.py"),
        Path("tools/semantic_atoms.py"),
        Path("tools/send.py"),
        Path("utils.py"),
        Path("utils.metta"),
        Path("iter.metta"),
        Path("transformations/semantic.py"),
    ]
    return {
        str(p): sha(p)
        for p in paths
        if p.name not in {"cycle19_report.py", "cycle19_finalize.py"}
    }


def assert_frozen():
    import subprocess

    path = PUBLIC / "cycle-19-selection.json"
    assert subprocess.check_output(["git", "show", f"HEAD:{path}"]) == path.read_bytes()
    lock = json.loads(path.read_text())
    assert lock["source_hashes"] == source_hashes(), "Frozen implementation changed"
    for path, digest in lock["locked_files"].items():
        assert sha(path) == digest, path
    return lock
