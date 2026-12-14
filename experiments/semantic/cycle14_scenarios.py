"""Selected integrated native integrity; authored mechanics never independent gold."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch
from perception.atomspace import AtomSpace, canonical
from perception.atom_pipeline import seed_atoms, role
from perception.contracts import Message
from perception.scheduling import Budget
from perception.integrated_profile import build_pipeline, publish_profile
from perception.composition import native_frames, normalized_graph
from .cycle14_runtime import configuration, RUNTIME, semantic, TEXT
from .cycle4_corpus import save

SCENARIOS = [
    ("ambiguous", "A Jaguar rested beside the bank."),
    ("ambiguous", "It stalked its prey beside the river."),
    ("names-a", "Alex repaired an engine."),
    ("names-b", "Alex inspected a reactor."),
    ("cross", "Alice inspected the pump. She repaired it."),
    ("active", "The mechanic repaired the engine."),
    ("passive", "The engine was repaired by the mechanic."),
    ("reverse", "The engine repaired the mechanic."),
    ("missing", "The engine was repaired."),
    ("nominal", "The inspection of the engine preceded its repair."),
    ("quantity", "Alice delivered three pumps yesterday."),
    ("negative", "Alice did not repair the pump."),
    ("question", "Did Alice repair the pump?"),
    ("hypothetical", "Alice might repair the pump."),
    ("attributed", "Alice said Bob repaired the pump, but Carol disagreed."),
]


def run(root, profile=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    config = configuration(root, profile=profile)
    encoder = extractor = None
    snapshots = []
    records = []
    forwards = []
    for variant in ["retained", "rebuilt"]:
        with AtomSpace(root / variant, RUNTIME) as space:
            p, loaded = build_pipeline(space, config)
            if encoder is not None:
                p.encoder, p.extractor = encoder, extractor
            encoder, extractor = p.encoder, p.extractor
            publish_profile(space, loaded)
            space.apply("contextual-seeds-v1", seed_atoms())
            # Rebuilding after full feature eviction forces new token inference.
            if variant == "rebuilt":
                encoder.contexts.clear()
                p.vectors.clear()
            before_forwards = encoder.forward_calls
            for i, (context, text) in enumerate(SCENARIOS):
                msg = Message(
                    "fixture-" + str(i),
                    "fixture",
                    "alice",
                    "2026-12-14T00:00:" + f"{i:02}Z",
                    text,
                    context,
                    {},
                )
                p.run(msg, Budget(120, 10000))
                assert not p.work(msg.message_id)
                before = semantic(space.atoms())
                p.run(msg, Budget(120, 10000))
                assert semantic(space.atoms()) == before
                if variant == "retained":
                    records.append(
                        dict(
                            id=msg.message_id,
                            context=context,
                            frames=native_frames(space, context),
                            graph=normalized_graph(space, context),
                            claims=p.current_claims(context),
                        )
                    )
            # Reversible identity hypotheses never acquire independent Support.
            proposals = {
                a[1]
                for a in space.atoms("Proposal")
                if a[2] in {"IDENTITY_BINDING", "PREDICATE_ALTERNATIVES"}
            }
            assert all(
                a[1] not in proposals and a[2] not in proposals
                for a in space.atoms("Support")
            )
            snapshots.append(semantic(space.atoms()))
            atoms = sorted(map(canonical, space.atoms()))
            forwards.append(encoder.forward_calls - before_forwards)
        with AtomSpace(root / variant, RUNTIME) as restarted:
            assert sorted(map(canonical, restarted.atoms())) == atoms
    assert snapshots[0] == snapshots[1]
    with AtomSpace(root / "faults", RUNTIME) as space:
        p, loaded = build_pipeline(space, config)
        p.encoder, p.extractor = encoder, extractor
        publish_profile(space, loaded)
        space.apply("contextual-seeds-v1", seed_atoms())
        msg = Message(
            "fault-main", "fixture", "alice", "2026-12-14T00:01:00Z", TEXT, "fault", {}
        )
        p.register(msg, Budget(120, 0))
        work = p.select_work(msg, p.work(msg.message_id), 0)
        ticket = p.prepare_operation(msg, work, Budget(120, 1))
        stop = asyncio.Event()
        stop.set()
        before = semantic(space.atoms())
        try:
            p.publish(ticket, Budget(120, 1, cancelled=stop))
            raise AssertionError("cancelled publish accepted")
        except asyncio.CancelledError:
            pass
        assert semantic(space.atoms()) == before
        original = space.apply

        def lost(*a, **kw):
            original(*a, **kw)
            raise TimeoutError("authored loss after durable commit")

        try:
            with patch.object(space, "apply", side_effect=lost):
                p.publish(ticket, Budget(120, 1))
        except TimeoutError:
            pass
        receipt = p.publish(ticket, Budget(120, 1))
        assert receipt["replayed"]
        p.run(msg, Budget(120, 10000))
        assert not p.work(msg.message_id)
        other = Message(
            "unrelated",
            "fixture",
            "bob",
            "2026-12-14T00:01:01Z",
            "A technician inspected a car.",
            "other",
            {},
        )
        p.run(other, Budget(120, 10000))
        unrelated = p.current_claims("other")
        claims = p.current_claims("fault")
        assert claims
        events = [
            role(c["expression"], "event")
            for c in claims
            if c["expression"][1] == "predicate:overheat"
        ]
        pln_before = [space.pln("fault", e) for e in events]
        # Prepare a real stale operation before source version invalidation.
        pending = Message(
            "pending",
            "fixture",
            "alice",
            "2026-12-14T00:01:02Z",
            "Alice repaired an engine.",
            "pending",
            {},
        )
        p.register(pending, Budget(120, 0))
        w = p.select_work(pending, p.work(pending.message_id), 0)
        stale = p.prepare_operation(pending, w, Budget(120, 1))
        p.invalidate(pending.message_id, "authorized-source-revision", reenter=False)
        before = semantic(space.atoms())
        try:
            p.publish(stale, Budget(120, 1))
            raise AssertionError("stale publish accepted")
        except RuntimeError as error:
            assert "stale_required_atom" in str(error)
        assert semantic(space.atoms()) == before
        p.invalidate(msg.message_id, "authorized-withdrawal", reenter=False)
        assert not p.current_claims("fault") and p.current_claims("other") == unrelated
        pln_after = [space.pln("fault", e) for e in events]
        assert all(
            not x.get("direct_evidence", []) for x in pln_after if isinstance(x, dict)
        )
        faults = dict(
            cancel_before_publish=True,
            lost_ack_replayed=True,
            stale_rejected=True,
            unrelated_preserved=True,
            claims_before=len(claims),
            claims_after=0,
            pln_before=pln_before,
            pln_after=pln_after,
            tombstones=[
                a for a in space.atoms("Proposal") if a[2] == "RETIRED_EVIDENCE"
            ],
        )
        save(root / "fault-atoms.json", space.atoms())
    result = dict(
        status="PASS",
        profile_id=loaded["id"],
        restart_exact=True,
        rebuild_exact=True,
        replay_exact=True,
        exclusions=["Delta", "Proposal OPERATION_COST"],
        cache_eviction_restoration_forwards=forwards,
        scenarios=records,
        faults=faults,
        scope="Authored mechanism tests; scope/ambiguity outcomes recorded without claiming semantic accuracy or independent task utility",
    )
    save(root / "results.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"scenarios", "faults"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--profile")
    a = p.parse_args()
    run(a.root, a.profile)
