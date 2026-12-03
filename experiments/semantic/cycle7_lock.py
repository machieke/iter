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
    "evidence-file-lock.json",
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
    if any(
        (root / (name + ".json")).exists()
        for name in ("selection-lock", "calibration-lock")
    ):
        raise ValueError(
            "Global locks are immutable; audit any necessary repair explicitly"
        )
    paths = []
    for directory in (
        "spectra",
        "sgd-conservative",
        "sgd-parser",
        "learned-coref",
        "learned-generative",
    ):
        files = sorted(p for p in (root / directory).iterdir() if p.is_file())
        if not files:
            raise ValueError("Missing immutable evidence population: " + directory)
        paths.extend(files)
    paths.extend(root / name for name in ("sgd-corpus.json", "sgd-schemas.json"))
    evidence = dict(
        schema="cycle7-exact-evidence-files-v1",
        scope="Training spectra and immutable automatic observation payloads, including sealed-final input outputs; no final annotations",
        files={str(p.relative_to(root)): sha(p) for p in sorted(paths)},
    )
    evidence_path = root / "evidence-file-lock.json"
    if evidence_path.exists() and json.loads(evidence_path.read_text()) != evidence:
        raise ValueError("Previously recorded evidence files changed")
    save(evidence_path, evidence)
    save("docs/semantic-perception/cycle-7-evidence-file-lock.json", evidence)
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
    evidence_bound = False
    for name in ("selection-lock", "calibration-lock"):
        path = root / (name + ".json")
        relative = "docs/semantic-perception/cycle-7-" + name + ".json"
        if (
            subprocess.check_output(["git", "show", "HEAD:" + relative])
            != path.read_bytes()
        ):
            raise ValueError("Final evaluation requires exact committed global locks")
        value = json.loads(path.read_text())
        evidence_bound |= "evidence-file-lock.json" in value["sources"]
        for source, checksum in value["sources"].items():
            if sha(root / source) != checksum:
                raise ValueError("Locked artifact changed: " + source)
    if evidence_bound:
        evidence = json.loads((root / "evidence-file-lock.json").read_text())
        for source, checksum in evidence["files"].items():
            if sha(root / source) != checksum:
                raise ValueError("Locked evidence payload changed: " + source)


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
