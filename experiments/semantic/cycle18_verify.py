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
        p.run(messages[late["id"]], Budget(120, 10000))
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
    rows = json.loads((ROOT / "development-new-S18/results.json").read_text())[
        "records"
    ]
    row = next(r for r in rows if r["case"] == "dev-nested:prefix-1")
    result = mutations(row["native"], row["expected"], row["alternatives"])
    assert all(r["rejected"] for r in result)
    from . import cycle16_verify as old

    old.negative_controls(out / "legacy")
    save(
        out / "results.json",
        dict(
            status="PASS",
            new_controls=result,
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
