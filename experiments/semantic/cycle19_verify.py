"""Pinned asset and fresh numerical/native verification without additional fits."""

import argparse
import json
import os
from pathlib import Path
from .cycle19_common import ROOT, configuration
from .cycle14_runtime import RUNTIME
from .cycle4_corpus import save


def standard(output, mode, profile):
    from . import cycle16_verify as old
    from . import cycle14_runtime as runtime

    os.environ.update(ITER_RUNTIME_V17="1", ITER_RUNTIME_V18="1")
    old.ROOT = ROOT
    old.configuration = lambda root, *a, **k: configuration(root, profile)
    if mode == "parity":
        runtime.configuration = lambda root, *a, **k: configuration(root, profile)
        runtime.TEXT = "Alice inspected the engine. She repaired the pump."
        runtime.pilot(output, profile)
    elif mode in {"faults", "neural"}:
        getattr(old, mode)(output)
    else:
        raise ValueError(mode)


def assets(output):
    import subprocess
    import sys
    import numpy as np
    import importlib.metadata
    from perception.integrated_profile import load_profile
    from .cycle8_corpus import sha
    from .cycle19_common import BASELINE

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    profiles = {a: load_profile(configuration(out, a)) for a in ["R19", "S18", "S19"]}
    environment = json.loads(
        Path("docs/semantic-perception/cycle-18-environment-lock.json").read_text()
    )
    for package, version in environment["packages"].items():
        assert importlib.metadata.version(package) == version, package
    helper = environment["system_helper_python"]
    assert (
        subprocess.check_output([helper["command"], "--version"], text=True).strip()
        == helper["version"]
    )
    for name, digest in environment["parser_files_sha256"].items():
        assert sha(Path(environment["parser_root"]) / name) == digest, name
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RUNTIME, text=True
        ).strip()
        == environment["native_runtime"]["revision"]
    )
    assert (
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=RUNTIME, text=True
        )
        == environment["native_runtime"]["status"]
    )
    model_root = profiles["R19"]["paths"]["encoder"]
    lock = json.loads((model_root / "asset-lock.json").read_text())
    files = {}
    for row in lock["files"]:
        path = model_root / row["name"]
        assert path.stat().st_size == row["bytes"] and sha(path) == row["sha256"]
        files[row["name"]] = row["sha256"]
    modules = [
        "perception/role_evidence.py",
        "perception/role_decisions.py",
        "perception/semantic_selection.py",
        "perception/identity_ranking.py",
        "perception/relation_evidence.py",
        "perception/lazy_encoder.py",
        "perception/registration_lattice.py",
        "perception/atom_lattice.py",
    ]
    unchanged = {}
    import hashlib

    for name in modules:
        baseline = subprocess.check_output(["git", "show", f"{BASELINE}:{name}"])
        assert (
            hashlib.sha256(baseline).hexdigest()
            == sha(name)
            == sha(ROOT / "R18" / name)
        )
        unchanged[name] = sha(name)
    role = json.loads(
        Path("docs/semantic-perception/cycle-16-profile-learned.json").read_text()
    )
    model = (
        Path("docs/semantic-perception") / role["artifacts"]["role"]["path"]
    ).resolve()
    features = Path(".semantic/cycle-14/role-train-encoding/features.npz").resolve()
    script = """import sys,numpy as np
from perception.role_evidence import RoleScorer
m=RoleScorer.load(sys.argv[1]);x=np.load(sys.argv[2])['x'][:128]
z=np.c_[np.ones(len(x)),(x-m.mean)/m.scale]
np.savez(sys.argv[3],scores=z@m.weight,attachment=z@m.attach_weight)
"""
    for name, folder in [("R18", (ROOT / "R18").resolve()), ("current", Path.cwd())]:
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(model),
                str(features),
                str(out / f"{name}.npz"),
            ],
            cwd=folder,
            env=dict(os.environ, PYTHONPATH=str(folder)),
            check=True,
        )
    before, after = np.load(out / "R18.npz"), np.load(out / "current.npz")
    drift = max(float(np.max(np.abs(before[k] - after[k]))) for k in before.files)
    assert drift <= 1e-10
    save(
        out / "results.json",
        dict(
            status="PASS",
            baseline=BASELINE,
            profiles={
                a: dict(id=p["id"], effective=p["effective"])
                for a, p in profiles.items()
            },
            encoder_files=files,
            unchanged_modules=unchanged,
            raw_score_rows=128,
            raw_score_max_abs=drift,
            tolerance=1e-10,
            features_sha256=sha(features),
            model_sha256=sha(model),
            parser=dict(
                package="en-core-web-sm",
                version=importlib.metadata.version("en-core-web-sm"),
            ),
            fits=0,
            environment_lock_sha256=sha(
                "docs/semantic-perception/cycle-18-environment-lock.json"
            ),
            parser_files_verified=len(environment["parser_files_sha256"]),
            native_runtime_verified=True,
            installation="Reused pinned installed environment/assets; not independent installation",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument(
        "--mode", required=True, choices=["assets", "faults", "neural", "parity"]
    )
    p.add_argument("--profile", default="S19")
    a = p.parse_args()
    os.environ.update(ITER_RUNTIME_V17="1", ITER_RUNTIME_V18="1", ITER_RUNTIME_V19="1")
    if a.mode == "assets":
        assets(a.output)
    else:
        standard(a.output, a.mode, a.profile)
