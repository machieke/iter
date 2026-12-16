"""Bounded runtime and native integrity checks; no fitting or label changes."""

import argparse
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch
from perception.atomspace import AtomSpace
from perception.atom_pipeline import seed_atoms, role
from perception.answer_transport import native_view, _scope
from perception.contracts import Message
from perception.integrated_profile import build_pipeline, publish_profile, load_profile
from perception.scheduling import Budget
from perception.contextual_revision import revision_work
from .cycle14_runtime import RUNTIME, semantic
from .cycle17_common import ROOT, configuration
from .cycle17_fixtures import development
from .cycle17_check import mutations
from .cycle4_corpus import save


def as_message(row):
    return Message(
        row["id"],
        "fixture",
        row["source"],
        row["timestamp"],
        row["text"],
        row["context"],
        row["provenance"],
    )


def revisions(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["ITER_RUNTIME_V17"] = "1"
    case = next(c for c in development() if c["name"] == "dev-mixed-message")
    cfg = configuration(out, "S")
    messages = {r["id"]: as_message(r) for r in case["messages"]}
    scope = _scope(dict(case["query"], conversation_id=case["context"]))
    records = []
    with AtomSpace(out / "native", RUNTIME) as space:
        p, profile = build_pipeline(space, cfg)
        publish_profile(space, profile)
        space.apply("contextual-seeds-v1", seed_atoms())

        def drain():
            for _ in range(16):
                todo = revision_work(space)
                if not todo:
                    return
                for mid, _ in todo:
                    p.run(messages[mid], Budget(120, 10000))
            raise AssertionError("Recovery did not drain")

        for row in case["messages"][:3]:
            p.run(messages[row["id"]], Budget(120, 10000))
            drain()
        original = case["messages"][1]
        clarifier = case["messages"][2]
        observed_before = native_view(space, scope)
        unaffected = {
            c["evidence"]
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:overheat"
        }
        repaired = [
            c
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:repair"
        ]
        active_groups = {
            a[4]
            for a in space.atoms("Support")
            if a[1] in {r["evidence"] for r in repaired}
        }
        event = next(
            role(c["expression"], "event")
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:overheat"
        )
        pln_before = space.pln(case["context"], event)
        assert pln_before["premises"] > 0 and pln_before["confidence"] > 0
        p.invalidate(
            clarifier["id"], "correction:" + case["messages"][3]["id"], reenter=False
        )
        pending = native_view(space, scope)
        assert (
            pending["manifest"]["pending_revisions"]
            and not pending["manifest"]["semantic_complete"]
        )
        assert unaffected == {
            c["evidence"]
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:overheat"
        }
        assert space.pln(case["context"], event) == pln_before
        # The obsolete current repair is retired before queued recovery publishes.
        assert not [
            c
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:repair"
        ]
        work = revision_work(space)[0][1]
        ticket = p.prepare_operation(messages[original["id"]], work, Budget(120, 1))
        apply = space.apply

        def lost(*a, **kw):
            apply(*a, **kw)
            raise TimeoutError("authored lost recovery acknowledgement")

        try:
            with patch.object(space, "apply", side_effect=lost):
                p.publish(ticket, Budget(120, 1))
        except TimeoutError:
            pass
        receipt = p.publish(ticket, Budget(120, 1))
        assert receipt["replayed"]
        recovered = native_view(space, scope)
        assert recovered["manifest"]["semantic_complete"]
        current_evidence = {
            c["evidence"]
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:repair"
        }
        assert active_groups == {
            a[4] for a in space.atoms("Support") if a[1] in current_evidence
        }
        assert space.pln(case["context"], event) == pln_before
        assert unaffected == {
            c["evidence"]
            for c in p.current_claims(case["context"])
            if c["expression"][1] == "predicate:overheat"
        }
        # Schedule another recovery, then withdraw its original before publication.
        from perception.contextual_revision import schedule

        adds, removes = schedule(p, work[1], ["integrity", "stale-original"])
        space.apply("integrity-schedule", adds, removes)
        stale = p.prepare_operation(messages[original["id"]], adds[0], Budget(120, 1))
        p.invalidate(original["id"], "authored-original-withdrawal", reenter=False)
        before = semantic(space.atoms())
        try:
            p.publish(stale, Budget(120, 1))
            raise AssertionError("Stale recovery published")
        except RuntimeError as error:
            assert "stale_required_atom" in str(error)
        assert before == semantic(space.atoms())
        assert not native_view(space, scope)["manifest"]["answers"]
        assert not revision_work(space)
        pln_after = space.pln(case["context"], event)
        assert (
            pln_after["premises"] == 0
            and pln_after["answer"] == "()"
            and not pln_after["stamps"]
        )
        history = native_view(
            space, _scope(dict(conversation_id=case["context"], mode="history"))
        )
        assert history["manifest"]["answers"]
        final = semantic(space.atoms())
        save(
            out / "views.json",
            dict(before=observed_before, pending=pending, recovered=recovered),
        )
        save(
            out / "pln.json",
            dict(before=pln_before, after=space.pln(case["context"], event)),
        )
        records = dict(
            pending_observation_explicit=True,
            unsupported_binding_retired=True,
            same_message_support_ids_preserved=True,
            lost_ack_replayed=True,
            original_withdrawal_beats_prepared_recovery=True,
            no_resurrection=True,
            historical_query_retains_original=True,
            original_support_groups_preserved=True,
            unaffected_pln_consequence_preserved=True,
            unsupported_pln_consequence_withdrawn=True,
        )
    with AtomSpace(out / "native", RUNTIME) as reopened:
        assert semantic(reopened.atoms()) == final
    # Native journal rebuild from the admitted transaction stream, independent owner.
    shutil.copytree(out / "native", out / "rebuilt")
    with AtomSpace(out / "rebuilt", RUNTIME) as rebuilt:
        assert semantic(rebuilt.atoms()) == final
    save(
        out / "results.json",
        dict(
            status="PASS",
            checks=records,
            restart_exact=True,
            journal_rebuild_exact=True,
            profile=profile["id"],
            exclusions=[
                "Delta transaction hashes",
                "OPERATION_COST operational telemetry",
            ],
        ),
    )


def controls(output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads(
        (ROOT / "development-S-recovery-pilot-v2/results.json").read_text()
    )["records"]
    row = rows[1]
    negative = mutations(row["native"], row["expected"], row["alternatives"])
    assert all(r["rejected"] for r in negative)
    from . import cycle16_verify as old

    old.negative_controls(out / "legacy")
    save(
        out / "results.json",
        dict(
            status="PASS",
            new_mutations=negative,
            legacy_mutations=json.loads((out / "legacy/results.json").read_text()),
        ),
    )


def standard(output, mode, profile):
    from . import cycle16_verify as old
    from . import cycle14_runtime as runtime

    old.ROOT = ROOT
    old.configuration = lambda root, *a, **kw: configuration(root, profile)
    os.environ["ITER_RUNTIME_V17"] = "1"
    if mode == "parity":
        runtime.configuration = lambda root, *a, **kw: configuration(root, profile)
        runtime.TEXT = "Alice inspected the engine. She repaired the pump."
        runtime.pilot(output, profile)
    elif mode == "neural":
        old.neural(output)
    elif mode == "faults":
        old.faults(output)
    else:
        raise ValueError(mode)


def assets(output):
    from . import cycle16_common as common
    from . import cycle16_verify as old

    common.ROOT = ROOT
    common.BASELINE = "b689a644f3d8c4fbc81f84c0718304e6ce550924"
    old.ROOT = ROOT
    old.assets(output)
    profiles = {a: load_profile(configuration(output, a)) for a in ["R", "S"]}
    save(
        Path(output) / "cycle17-profiles.json",
        {a: {k: p[k] for k in ["id", "effective"]} for a, p in profiles.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--profile", default="S")
    a = p.parse_args()
    if a.mode in {"parity", "faults", "neural"}:
        standard(a.output, a.mode, a.profile)
    else:
        globals()[a.mode](a.output)
