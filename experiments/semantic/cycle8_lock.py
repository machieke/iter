"""Immutable, committed global selections and evidence before label release."""

import argparse
import json
import subprocess
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_data import read

SELECTIONS = (
    "retrieval-selection",
    "primary-calibration",
    "width-selection",
    "width-encoder-costs",
    "encoder-router-selection",
    "dialogue-selection",
    "relational-selection",
    "active-selection",
    "method-registry",
    "metric-registry",
    "student-registry",
    "teacher-training",
    "training-exposure",
    "model-view-lock",
    "parser-lock",
    "relation-vocabulary",
    "power-plan",
    "highwidth-plan",
    "plan",
    "resource-limits",
    "primary-tier",
    "numerical-tier",
    "corpus-summary",
    "multiwoz-summary",
    "redocred-summary",
    "leakage-audit",
    "student-live-cost",
    "native-admission",
    "student-admission",
    "multiwoz-parser-admission",
    "relation-joint-admission",
    "evidence-file-lock",
)
CALIBRATIONS = (
    "primary-calibration",
    "width-selection",
    "dialogue-selection",
    "relational-selection",
    "active-selection",
)
SEALED = {
    "sealed-final-labels.json": ("corpus-summary", "sealed_labels_sha256"),
    "multiwoz-sealed-labels.json": ("multiwoz-summary", "labels_sha256"),
    "redocred-sealed-labels.json": ("redocred-summary", "labels_sha256"),
}
EVIDENCE = (
    "multiwoz-conservative",
    "multiwoz-parser",
    "relations-conservative",
    "relations-parser",
    "relations-coref",
    "relations-constrained",
    "relations-unconstrained",
)


def freeze(root):
    root = Path(root)
    if any(
        (root / (name + ".json")).exists()
        for name in ("selection-lock", "calibration-lock")
    ):
        raise ValueError("Global locks are immutable")
    if any((root / name).stat().st_mode & 0o777 for name in SEALED):
        raise ValueError(
            "Final annotations must remain mode 000 until committed locks verify"
        )
    if read("leakage-audit", root)["status"] != "PASS":
        raise ValueError("Leakage audit must pass")
    paths = []
    for directory in EVIDENCE:
        files = sorted((root / directory).glob("*.json"))
        if not files:
            raise ValueError("Missing automatic evidence: " + directory)
        paths.extend(files)
    for name in (
        "rows.jsonl",
        "inventory.json",
        "manifest.json.gz",
        "multiwoz-corpus.json",
        "multiwoz-schemas.json",
        "multiwoz-manifest.json",
        "redocred-corpus.json",
        "redocred-manifest.json",
        "episodic-snapshots.sqlite3",
    ):
        paths.append(root / name)
    paths.extend((root / "scores/calibration").glob("*.npz"))
    paths.extend((root / "scores/development").glob("*.npz"))
    fitted = {}
    for case in read("method-registry", root).values():
        entry = case.get("entry")
        if entry and case["status"] == "COMPLETED":
            path = Path(entry["path"])
            actual = sha(path)
            if actual != entry["sha256"]:
                raise ValueError("Fitted array changed: " + str(path))
            fitted[str(path)] = actual
    native = {}
    for path in sorted((root / "vectors").rglob("*")):
        if path.is_file():
            native[str(path.relative_to(root))] = sha(path)
    evidence = dict(
        schema="cycle8-exact-evidence-v1",
        files={str(p.relative_to(root)): sha(p) for p in sorted(paths)},
        fitted_arrays=fitted,
        native_cache=native,
        scope="Exact source inputs, fitted arrays, development/calibration scores and automatic observations including final inputs; no final annotation values",
        expected_sealed_hashes={
            name: read(summary, root)[key] for name, (summary, key) in SEALED.items()
        },
    )
    save(root / "evidence-file-lock.json", evidence)
    save("docs/semantic-perception/cycle-8-evidence-file-lock.json", evidence)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for name, sources in (
        ("selection-lock", SELECTIONS),
        ("calibration-lock", CALIBRATIONS),
    ):
        value = dict(
            schema="cycle8-global-lock-v1",
            sources={s + ".json": sha(root / (s + ".json")) for s in sources},
            prerequisite_revision=revision,
            final_labels_access="Mode 000 until exact public global locks are committed",
            fit_scope="Cycle 6 training supervision, independent relation training, Cycle 8 calibration and development only",
            seed=7,
        )
        value["lock_id"] = "cycle8:" + digest(value)
        save(root / (name + ".json"), value)
        save("docs/semantic-perception/cycle-8-" + name + ".json", value)


def verify_final_locks(root):
    root = Path(root)
    for name in ("selection-lock", "calibration-lock"):
        path = root / (name + ".json")
        relative = "docs/semantic-perception/cycle-8-" + name + ".json"
        if (
            subprocess.check_output(["git", "show", "HEAD:" + relative])
            != path.read_bytes()
        ):
            raise ValueError("Exact global locks must be committed before final labels")
        for source, checksum in json.loads(path.read_text())["sources"].items():
            if sha(root / source) != checksum:
                raise ValueError("Locked selection changed: " + source)
    evidence = read("evidence-file-lock", root)
    for key in ("files", "native_cache"):
        for source, checksum in evidence[key].items():
            if sha(root / source) != checksum:
                raise ValueError("Locked evidence changed: " + source)
    for source, checksum in evidence["fitted_arrays"].items():
        if sha(source) != checksum:
            raise ValueError("Locked fitted array changed: " + source)


def release(root):
    root = Path(root)
    verify_final_locks(root)
    hashes = read("evidence-file-lock", root)["expected_sealed_hashes"]
    for name in SEALED:
        (root / name).chmod(0o600)
        if sha(root / name) != hashes[name]:
            for sealed in SEALED:
                (root / sealed).chmod(0)
            raise ValueError("Sealed final annotation hash changed")
    save(
        root / "final-label-release.json",
        dict(
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            sources=hashes,
            reason="All global selection, calibration and exact evidence locks committed before annotation release",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "verify", "release"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"freeze": freeze, "verify": verify_final_locks, "release": release}[a.stage](
        a.root
    )
