"""Native integrity checks and independent corruptions of the answer checker."""

import argparse
import asyncio
from unittest.mock import patch
from perception.atom_pipeline import seed_atoms
from perception.contracts import Message
from perception.integrated_profile import build_pipeline, publish_profile
from perception.scheduling import Budget
from .cycle14_runtime import semantic

import copy
import json
import shutil
from pathlib import Path

from perception.atomspace import AtomSpace, canonical
from perception.atom_pipeline import AtomPipeline
from perception.answer_transport import native_view, _scope
from .cycle14_runtime import RUNTIME
from .cycle16_common import ROOT, configuration
from .cycle16_check import check
from .cycle16_fixtures import development
from .cycle4_corpus import save


TEXT = "Alice inspected the engine. She repaired the pump."


def negative_controls(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    records = json.loads(
        (ROOT / "development-composition-full/results.json").read_text()
    )["records"]
    examples = {r["case"]: r for r in records}
    cases = {c["name"]: c for c in development()}
    results = []
    for kind in [
        "reverse_roles",
        "wrong_event",
        "remove_participant",
        "polarity",
        "attribution",
        "extra_event",
        "conflicting_duplicate",
        "stale_evidence",
        "source_version",
        "missing_detail",
    ]:
        case = "coordination" if kind == "remove_participant" else "direction"
        view = copy.deepcopy(examples[case]["native"])
        specs = cases[case]["expected"]
        assert check(view, specs)["correct"]
        aid = view["manifest"]["answers"][0]
        a = view["records"][aid]["value"]
        if kind == "reverse_roles":
            for bid in a["bindings"]:
                b = view["records"][bid]["value"]
                b["role"] = "patient" if b["role"] == "agent" else "agent"
        elif kind == "wrong_event":
            a["event"] = "another-event"
        elif kind == "remove_participant":
            a["bindings"].pop(0)
        elif kind == "polarity":
            a["polarity"] = "NEGATIVE"
        elif kind == "attribution":
            a["attribution"] = "REPORTED"
        elif kind in {"extra_event", "conflicting_duplicate"}:
            duplicate = copy.deepcopy(view["records"][aid])
            duplicate["value"]["assertion"] = "extra-assertion"
            duplicate["value"]["event"] = (
                "unexpected-event" if kind == "extra_event" else a["event"]
            )
            duplicate["value"]["polarity"] = "NEGATIVE"
            view["records"]["extra-assertion"] = duplicate
            view["manifest"]["answers"].append("extra-assertion")
        elif kind == "stale_evidence":
            view["records"][a["evidence"][0]]["value"]["active"] = False
        elif kind == "source_version":
            view["records"][a["source"]]["value"]["versions"][0][0] = (
                "stale-source-version"
            )
        elif kind == "missing_detail":
            del view["records"][a["bindings"][0]]
        result = check(view, specs)
        assert not result["correct"], kind
        results.append(dict(mutation=kind, check=result))
    save(
        out / "results.json",
        dict(
            status="PASS",
            negative_controls=results,
            scope="Authored evaluator corruption checks, not quality samples",
        ),
    )


def dependencies(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "development-integrity-prefixes/native"
    results = []
    for target in ["dev-reference-clarification-p", "dev-reference-clarification-c"]:
        folder = out / target
        shutil.copytree(source, folder)
        with AtomSpace(folder, RUNTIME) as space:
            scope = _scope(
                dict(
                    conversation_id="dev-reference-clarification",
                    predicates=["predicate:repair"],
                )
            )
            other = _scope(dict(conversation_id="dev-shared"))
            before = native_view(space, scope)
            unrelated = native_view(space, other)
            assert len(before["manifest"]["answers"]) == 1
            old_atoms = space.atoms()
            old_assertions = space.atoms("Assertion")
            AtomPipeline(space).withdraw(target)
            after = native_view(space, scope)
            assert not after["manifest"]["answers"]
            assert native_view(space, other) == unrelated
            assert space.atoms("Assertion") == old_assertions
            snapshot = sorted(map(canonical, space.atoms()))
            results.append(
                dict(
                    target=target,
                    before_answers=1,
                    after_answers=0,
                    unrelated_preserved=True,
                    history_preserved=True,
                    atoms_before=len(old_atoms),
                    atoms_after=len(snapshot),
                )
            )
        with AtomSpace(folder, RUNTIME) as space:
            assert sorted(map(canonical, space.atoms())) == snapshot
            assert not native_view(space, scope)["manifest"]["answers"]
    save(
        out / "results.json",
        dict(status="PASS", withdrawal=results, restart_exact=True),
    )


def parity(output):
    from . import cycle14_runtime as old

    old.configuration = configuration
    old.TEXT = TEXT
    old.pilot(output, "reference-composition")


def neural(output):
    from . import cycle14_verify as old

    old.ROOT = ROOT
    old.neural(output)


def faults(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cfg = configuration(output, "reference-composition")
    with AtomSpace(output / "native", RUNTIME) as space:
        p, profile = build_pipeline(space, cfg)
        publish_profile(space, profile)
        space.apply("contextual-seeds-v1", seed_atoms())
        msg = Message("fault-main", "fixture", "alice", "0", TEXT, "fault", {})
        p.register(msg, Budget(120, 0))
        work = p.select_work(msg, p.work(msg.message_id), 0)
        ticket = p.prepare_operation(msg, work, Budget(120, 1))
        cancelled = asyncio.Event()
        cancelled.set()
        before = semantic(space.atoms())
        try:
            p.publish(ticket, Budget(120, 1, cancelled=cancelled))
            raise AssertionError("Cancelled publish accepted")
        except asyncio.CancelledError:
            pass
        assert semantic(space.atoms()) == before
        original = space.apply

        def lost(*a, **kw):
            original(*a, **kw)
            raise TimeoutError(
                "authored acknowledgement loss after durable publication"
            )

        try:
            with patch.object(space, "apply", side_effect=lost):
                p.publish(ticket, Budget(120, 1))
        except TimeoutError:
            pass
        receipt = p.publish(ticket, Budget(120, 1))
        assert receipt["replayed"]
        p.run(msg, Budget(120, 10000))
        assert not p.work(msg.message_id)
        first = semantic(space.atoms())
        p.run(msg, Budget(120, 10000))
        assert semantic(space.atoms()) == first
        pending = Message(
            "stale", "fixture", "alice", "1", "Mira repaired a pump.", "stale", {}
        )
        p.register(pending, Budget(120, 0))
        work = p.select_work(pending, p.work(pending.message_id), 0)
        stale = p.prepare_operation(pending, work, Budget(120, 1))
        p.invalidate(pending.message_id, "authored-version-change", reenter=False)
        before = semantic(space.atoms())
        try:
            p.publish(stale, Budget(120, 1))
            raise AssertionError("Stale operation accepted")
        except RuntimeError as error:
            assert "stale_required_atom" in str(error)
        assert semantic(space.atoms()) == before
        snapshot = semantic(space.atoms())
        encoder, extractor = p.encoder, p.extractor
    with AtomSpace(output / "native", RUNTIME) as space:
        assert semantic(space.atoms()) == snapshot
    with AtomSpace(output / "rebuilt", RUNTIME) as space:
        p, profile = build_pipeline(space, cfg)
        p.encoder = encoder
        p.extractor = extractor
        p.encoder.contexts.clear()
        p.vectors.clear()
        publish_profile(space, profile)
        space.apply("contextual-seeds-v1", seed_atoms())
        p.run(msg, Budget(120, 10000))
        rebuilt = semantic(space.atoms())
        # first contains exactly the same message/state; fault transaction hashes
        # and OPERATION_COST are the only exclusions in semantic().
        assert rebuilt == first
    save(
        output / "results.json",
        dict(
            status="PASS",
            profile_id=profile["id"],
            cancel_before_publish=True,
            lost_ack_replayed=True,
            stale_version_rejected=True,
            restart_exact=True,
            rebuild_exact=True,
            replay_exact=True,
            forwards=encoder.forward_calls,
            exclusions=[
                "Delta transaction hashes",
                "Proposal OPERATION_COST telemetry",
            ],
        ),
    )


def assets(output):
    import os
    import subprocess
    import sys
    import numpy as np
    from .cycle16_common import PUBLIC, BASELINE
    from .cycle8_corpus import sha
    from perception.integrated_profile import load_profile

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    models = {}
    for name in ["reference", "learned", "reference-composition"]:
        profile = load_profile(configuration(out, name))
        models[name] = {k: profile[k] for k in ["id", "effective"]}
    changed = {}
    baseline = ROOT.resolve() / "baseline"
    for path in [
        "perception/role_evidence.py",
        "perception/role_candidates.py",
        "perception/role_decisions.py",
        "perception/span_selection.py",
        "perception/identity_ranking.py",
        "perception/predicate_evidence.py",
        "perception/lazy_encoder.py",
    ]:
        if Path(path).exists():
            assert sha(path) == sha(baseline / path), path
            changed[path] = sha(path)
    profile = json.loads((PUBLIC / "cycle-16-profile-learned.json").read_text())
    model = (PUBLIC / profile["artifacts"]["role"]["path"]).resolve()
    features = Path(".semantic/cycle-14/role-train-encoding/features.npz").resolve()
    script = """import sys,numpy as np
from perception.role_evidence import RoleScorer
m=RoleScorer.load(sys.argv[1]);x=np.load(sys.argv[2])['x'][:128]
z=np.c_[np.ones(len(x)),(x-m.mean)/m.scale]
np.savez(sys.argv[3],scores=z@m.weight,attachment=z@m.attach_weight)
"""
    for name, folder in [("baseline", baseline), ("current", Path.cwd())]:
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(model),
                str(features),
                str(out / (name + ".npz")),
            ],
            cwd=folder,
            env=dict(os.environ, PYTHONPATH=str(folder)),
            check=True,
        )
    a, b = np.load(out / "baseline.npz"), np.load(out / "current.npz")
    drift = max(float(np.max(np.abs(a[k] - b[k]))) for k in a.files)
    assert drift <= 1e-10
    packet = Path(".semantic/cycle-14/annotation/blind-packet.jsonl")
    packet_hash = sha(packet)
    assert (
        packet_hash
        == "6e2299cc0726e573840c8f2054cbc6660366cd6a4922f4f8020575b7374ac670"
    )
    save(
        out / "results.json",
        dict(
            status="PASS",
            baseline=BASELINE,
            profiles=models,
            unchanged_modules=changed,
            model_sha256=sha(model),
            features_sha256=sha(features),
            raw_score_rows=128,
            raw_score_max_abs=drift,
            packet_sha256=packet_hash,
            reviewed_messages=0,
            reviewed_sequences=0,
            fits=0,
            environment="reused pinned environment and assets; distinct baseline/current source imports",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=[
            "negative_controls",
            "dependencies",
            "parity",
            "neural",
            "faults",
            "assets",
        ],
        required=True,
    )
    p.add_argument("--output", required=True)
    a = p.parse_args()
    globals()[a.mode](a.output)
