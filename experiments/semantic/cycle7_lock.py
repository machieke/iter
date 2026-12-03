"""Commit-bound selection/calibration locks and final-label release."""

import argparse
import json
import subprocess
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle6_corpus import sha

SELECTIONS = [
    "candidate-selection.json",
    "primary-selection.json",
    "alignment-selection.json",
    "dialogue-selection.json",
    "pln-quality-selection.json",
    "relational-selection.json",
    "active-selection.json",
    "width-selection.json",
    "joint-selection.json",
    "anytime-selection.json",
    "native-conditioning-selection.json",
    "conditioning-development.json",
    "expansion-admission.json",
    "highwidth/admission-1000.json",
    "map-registry.json",
    "learned-map-registry.json",
    "control-map-registry.json",
    "readout-registry.json",
    "joint-map-registry.json",
]
CALIBRATIONS = [
    "primary-calibration.json",
    "dialogue-selection.json",
    "pln-quality-selection.json",
    "width-selection.json",
    "active-selection.json",
]
DATA = [
    "corpus-summary.json",
    "sgd-summary.json",
    "features.json",
    "parser-lock.json",
    "global-top20-0.npz",
    "global-top20-1.npz",
    "global-top20-2.npz",
    "learned-coref/identity.json",
    "learned-generative/identity.json",
]
SEALED = ["sealed-final-labels.json", "sgd-sealed-labels.json"]


def freeze(root):
    root = Path(root)
    for name in SEALED:
        if (root / name).stat().st_mode & 0o777:
            raise ValueError(
                "Selection must finish while final annotation files are inaccessible"
            )
    for name, sources in [
        ("selection-lock", SELECTIONS + DATA),
        ("calibration-lock", CALIBRATIONS),
    ]:
        path = root / (name + ".json")
        if path.exists():
            raise ValueError(
                "Global locks are immutable; audit any necessary repair explicitly"
            )
        value = dict(
            schema="cycle7-exact-artifact-lock-v1",
            seed=7,
            sources={s: sha(root / s) for s in sources},
            prerequisite_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            final_labels_access="Filesystem mode 000, unprivileged research UID, until committed locks verify",
            fit_scope="Training labels for shared candidate classifiers; calibration-only probability and truth conversion; development-only choices",
        )
        value["lock_id"] = "cycle7:" + digest(value)
        save(path, value)
        save("docs/semantic-perception/cycle-7-" + name + ".json", value)


def verify_final_locks(root):
    root = Path(root)
    for name in ("selection-lock", "calibration-lock"):
        path = root / (name + ".json")
        relative = "docs/semantic-perception/cycle-7-" + name + ".json"
        if (
            subprocess.check_output(["git", "show", "HEAD:" + relative])
            != path.read_bytes()
        ):
            raise ValueError("Final evaluation requires exact committed global locks")
        value = json.loads(path.read_text())
        for source, checksum in value["sources"].items():
            if sha(root / source) != checksum:
                raise ValueError("Locked artifact changed: " + source)


def release(root):
    root = Path(root)
    verify_final_locks(root)
    for name in SEALED:
        (root / name).chmod(0o600)
    save(
        root / "final-label-release.json",
        dict(
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            sources={s: sha(root / s) for s in SEALED},
            reason="All selections/calibrations committed before final scores",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "verify", "release"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(freeze=freeze, verify=verify_final_locks, release=release)[a.stage](a.root)
