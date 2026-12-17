"""Affected native integrity and unchanged model controls, without fitting."""

import argparse
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from perception.atomspace import AtomSpace
from perception.atom_pipeline import seed_atoms
from perception.answer_transport import native_view, _scope
from perception.contextual_revision import revision_work
from perception.integrated_profile import build_pipeline
from perception.integrated_profile import publish_profile
from perception.scheduling import Budget
from .cycle14_runtime import RUNTIME, semantic
from .cycle18_common import ROOT, configuration
from .cycle18_fixtures import message
from .cycle18_check import check, mutations
from .cycle4_corpus import save


def inventory(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(ITER_RUNTIME_V17="1", ITER_RUNTIME_V18="1")
    case = next(
        c
        for c in json.loads(
            Path("docs/semantic-perception/cycle-18-fixture-lock.json").read_text()
        )["development"]
        if c["name"] == "dev-inventory"
    )
    save(out / "expectations-before-ingress.json", case)
    messages = {r["id"]: message(r) for r in case["messages"]}
    scope = _scope(dict(case["query"], conversation_id=case["context"]))
    checkpoints, receipts = [], {}
    with AtomSpace(out / "native", RUNTIME) as space:
        p, profile = build_pipeline(space, configuration(out, "S18"))
        publish_profile(space, profile)
        space.apply("contextual-seeds-v1", seed_atoms())

        def drain():
            for _ in range(16):
                work = revision_work(space)
                if not work:
                    return
                for mid in sorted({m for m, _ in work}):
                    p.run(messages[mid], Budget(120, 10000))
            raise AssertionError("Bounded recovery exhausted")

        def capture(row):
            view = native_view(space, scope)
            outcome = check(view, row["expected"], row["alternatives"])
            checkpoints.append(dict(input=row["id"], view=view, check=outcome))
            save(out / "checkpoints.json", checkpoints)
            assert outcome["correct"], outcome

        for row in case["messages"][:3]:
            p.run(messages[row["id"]], Budget(120, 10000))
            drain()
            capture(row)
        original = case["messages"][2]
        omitted = case["messages"][0]
        p.invalidate(
            omitted["id"], "authored-omitted-candidate-withdrawal", reenter=False
        )
        work = revision_work(space)
        assert work, (
            "Omitted source must invalidate overflow, despite not being retained"
        )
        prepared = p.prepare_operation(
            messages[original["id"]], work[0][1], Budget(120, 1)
        )
        original_apply = space.apply

        def lost(*args, **kwargs):
            original_apply(*args, **kwargs)
            raise TimeoutError("authored inventory recovery acknowledgement loss")

        try:
            with patch.object(space, "apply", side_effect=lost):
                p.publish(prepared, Budget(120, 1))
        except TimeoutError:
            pass
        assert p.publish(prepared, Budget(120, 1))["replayed"]
        drain()
        # The withdrawal ingress itself is deliberately omitted here: native
        # invalidation is the tested operation; expected inventory is unchanged.
        capture(case["messages"][3])
        receipts.update(
            omitted_source_recovery=True, overflow_17_to_16=True, lost_ack_replay=True
        )

        from perception.contextual_revision import schedule

        adds, removes = schedule(p, prepared["occurrence"], ["authored", "pre-arrival"])
        space.apply("prepare-before-late-arrival", adds, removes)
        stale = p.prepare_operation(messages[original["id"]], adds[0], Budget(120, 1))
        late = case["messages"][4]
        p.register(messages[late["id"]], Budget(120, 0))
        before = semantic(space.atoms())
        try:
            p.publish(stale, Budget(120, 1))
            raise AssertionError(
                "Pre-arrival inventory published after context revision"
            )
        except RuntimeError as error:
            assert "stale_required_atom" in str(error)
        assert semantic(space.atoms()) == before
        after_registration = p.prepare_operation(
            messages[original["id"]], adds[0], Budget(120, 1)
        )
        prior_context = p.context_version(case["context"])
        p.run(messages[late["id"]], Budget(120, 10000))
        assert p.context_version(case["context"]) != prior_context
        assert not space.query(["Active", prior_context])
        try:
            p.publish(after_registration, Budget(120, 1))
            raise AssertionError(
                "Pre-eligibility inventory published after source Support"
            )
        except RuntimeError as error:
            assert "stale_required_atom" in str(error)
        assert revision_work(space), (
            "New eligible earlier source must schedule recovery"
        )
        pending = native_view(space, scope)
        assert not pending["manifest"]["semantic_complete"]
        drain()
        capture(late)
        receipts.update(
            late_earlier_source_16_to_17=True,
            pending_inventory_explicit=True,
            prepared_inventory_guarded=True,
            source_arrival_publication_atomic=True,
            post_registration_pre_eligibility_guard=True,
        )
        p.invalidate(
            late["id"], "correction:" + case["messages"][5]["id"], reenter=False
        )
        p.run(messages[case["messages"][5]["id"]], Budget(120, 10000))
        drain()
        capture(case["messages"][5])
        snapshot = semantic(space.atoms())
        save(out / "atoms.json", space.atoms())
    with AtomSpace(out / "native", RUNTIME) as reopened:
        assert semantic(reopened.atoms()) == snapshot
    shutil.copytree(out / "native", out / "rebuilt")
    with AtomSpace(out / "rebuilt", RUNTIME) as rebuilt:
        assert semantic(rebuilt.atoms()) == snapshot
    receipts.update(restart_exact=True, journal_rebuild_exact=True)
    # Reuse the unchanged lifecycle integrity procedure under the new profile.
    from . import cycle17_verify as old

    old.configuration = lambda root, *a, **k: configuration(root, "S18")
    old.revisions(out / "recovery")
    save(
        out / "results.json",
        dict(
            status="PASS",
            profile_id=profile["id"],
            checks=receipts,
            checkpoints=len(checkpoints),
            recovery=json.loads((out / "recovery/results.json").read_text()),
        ),
    )


def controls(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((ROOT / "development-new-S18-repair/results.json").read_text())[
        "records"
    ]
    row = next(r for r in rows if r["case"] == "dev-nested:prefix-1")
    assert check(row["native"], row["expected"], row["alternatives"])["correct"]
    result = mutations(row["native"], row["expected"], row["alternatives"])
    assert all(r["rejected"] for r in result)
    # Re-score retained native outputs; this starts no native service or inference.
    from .cycle8_corpus import sha

    case = next(
        c
        for c in json.loads(
            Path("docs/semantic-perception/cycle-18-fixture-lock.json").read_text()
        )["development"]
        if c["name"] == "dev-inventory"
    )
    expected = {r["id"]: r for r in case["messages"]}
    source = ROOT / "diagnostic-6-inventory-recovery/checkpoints.json"
    rescored = []
    for saved in json.loads(source.read_text()):
        spec = expected[saved["input"]]
        outcome = check(saved["view"], spec["expected"], spec["alternatives"])
        assert outcome["correct"]
        rescored.append(dict(input=saved["input"], outcome=outcome))
    from . import cycle16_verify as old

    old.negative_controls(out / "legacy")
    save(
        out / "results.json",
        dict(
            status="PASS",
            new_controls=result,
            retained_native_views_rescored=rescored,
            retained_view_sha256=sha(source),
            evaluator_sha256=sha("experiments/semantic/cycle18_check.py"),
            no_new_native_diagnostic=True,
            legacy=json.loads((out / "legacy/results.json").read_text()),
        ),
    )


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


def profile(output):
    import threading
    from perception.atom_service import AtomServer
    from perception.integrated_profile import load_profile
    from perception.integrated_runtime import requested_id
    from tools.semantic_atoms import run

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(ITER_RUNTIME_V17="1", ITER_RUNTIME_V18="1")
    cfg = configuration(out, "S18")
    save(out / "config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})
    os.environ["ITER_SEMANTIC_CONFIG"] = str(out / "config.json")
    profiles = {
        arm: load_profile(configuration(out, arm)) for arm in ["R18", "S17", "S18"]
    }
    assert (
        profiles["R18"]["id"]
        == "executed-profile-v16:8c38a6f1466ca61e22d9414bf52c54be78ca5e0c15129f6aca38f27b82092196"
    )
    assert (
        profiles["S17"]["id"]
        == "executed-profile-v17:358a9f0311906ee985b92e092ee32e97aedf55c30d3b980332f209550288ab16"
    )
    assert requested_id(cfg) == profiles["S18"]["id"]
    results = []
    with AtomSpace(out / "native", RUNTIME) as space:
        publish_profile(space, profiles["S18"])
        with AtomServer(cfg["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for action, options in [
                    ("jobs", dict(conversation_id="absent")),
                    ("answers", dict(conversation_id="c", mode="invalid")),
                    ("answers", dict(conversation_id="c", unexpected="x" * 10000)),
                ]:
                    text = run(action, json.dumps(options))
                    value = json.loads(text)
                    assert len(text) <= 5000 and value["status"] == "QUERY_REJECTED"
                    results.append(
                        dict(action=action, characters=len(text), response=value)
                    )
                changed = configuration(out, "S17")
                save(
                    out / "wrong-profile.json",
                    {k: v for k, v in changed.items() if not k.startswith("_")},
                )
                os.environ["ITER_SEMANTIC_CONFIG"] = str(out / "wrong-profile.json")
                rejected = json.loads(
                    run("answers", json.dumps(dict(conversation_id="c")))
                )
                assert (
                    rejected["status"] == "UNAVAILABLE_CONFIGURATION"
                    and not rejected["semantic_complete"]
                )
                results.append(dict(profile_mismatch=rejected))
            finally:
                server.shutdown()
                thread.join()
    standard(out / "parity", "parity", "S18")
    save(
        out / "results.json",
        dict(
            status="PASS",
            profiles={a: p["id"] for a, p in profiles.items()},
            error_paths=results,
            parity=json.loads((out / "parity/results.json").read_text()),
        ),
    )


def assets(output):
    import subprocess
    import sys
    import numpy as np
    import importlib.metadata
    from perception.integrated_profile import load_profile
    from .cycle8_corpus import sha
    from .cycle18_common import BASELINE

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    profiles = {a: load_profile(configuration(out, a)) for a in ["R18", "S17", "S18"]}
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
    model_root = profiles["R18"]["paths"]["encoder"]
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
            == sha(ROOT / "R17" / name)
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
    for name, folder in [("R17", (ROOT / "R17").resolve()), ("current", Path.cwd())]:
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
    before, after = np.load(out / "R17.npz"), np.load(out / "current.npz")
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


def annotation(output):
    import subprocess
    import sys
    from perception.annotation_review import SECTIONS, blank_labels, text_hash

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    text = "Authored mechanical import fixture."
    row = dict(
        schema_version=1,
        id="authored-mechanical-fixture-not-a-review",
        source_group="authored-test",
        source="authored mechanical fixture, not independent review",
        license="repository test",
        split="development",
        version=1,
        prefix=1,
        turns=[
            dict(id="0", speaker="test", text=text, text_hash=text_hash(text), index=0)
        ],
        masks={k: False for k in SECTIONS},
        labels=blank_labels(),
        reviews=[],
        adjudication=None,
    )
    source, target = (
        out / "marked-test-input.jsonl",
        out / "marked-unreviewed-import.jsonl",
    )
    source.write_text(json.dumps(row) + "\n")
    save(
        out / "expectations-before-import.json",
        dict(
            authored_only=True,
            reviewed_count=0,
            checks=[
                "existing unreviewed pilot validates",
                "unreviewed authored import succeeds",
                "reviewed import without provenance rejects",
                "immutable destination rejects overwrite",
            ],
        ),
    )
    cases = [
        (
            "existing-pilot",
            [".semantic/cycle-15/annotation-pilot/review-form.jsonl"],
            True,
        ),
        ("marked-import", [str(source), "--output", str(target)], True),
        ("missing-review", [str(source), "--reviewed"], False),
        ("immutable-import", [str(source), "--output", str(target)], False),
    ]
    records = []
    for name, args, success in cases:
        proc = subprocess.run(
            [sys.executable, "-m", "perception.annotation_review", *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        records.append(
            dict(
                name=name,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        )
        save(out / "calls.json", records)
        assert (proc.returncode == 0) == success
    assert json.loads(target.read_text()) == row
    save(
        out / "results.json",
        dict(
            status="PASS",
            mechanical_checks=4,
            actual_reviewed_messages=0,
            actual_reviewed_sequences=0,
            authored_fixture_only=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--profile", default="S18")
    args = parser.parse_args()
    if args.mode in {"parity", "faults", "neural"}:
        standard(args.output, args.mode, args.profile)
    else:
        globals()[args.mode](args.output)
