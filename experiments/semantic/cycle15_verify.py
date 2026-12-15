"""Fresh source refits, encoder verification and targeted native commit faults."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from perception.role_decisions import RoleReadout
from perception.atomspace import AtomSpace
from perception.atom_pipeline import seed_atoms
from perception.contracts import Message
from perception.integrated_profile import build_pipeline, publish_profile
from perception.scheduling import Budget
from .cycle15_runtime import configuration, RUNTIME, TEXT
from .cycle15_common import ROOT, OLD, PUBLIC
from .cycle14_runtime import semantic
from .cycle4_corpus import save
from .cycle8_corpus import sha


def monitor(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    child = output / "child.py"
    child.write_text(
        "import subprocess,sys,time\nfrom pathlib import Path\np=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)\nPath(sys.argv[1]).write_text(str(p.pid))\ntime.sleep(60)\n"
    )
    pidfile = output / "escaped.pid"
    wrapper = output / "inject.py"
    wrapper.write_text(
        "from experiments.semantic import cycle15_supervise as s\noriginal=s.disk_bytes\ncount=0\ndef broken(root,observe):\n global count\n count+=1\n if count>=3:\n  observe(dict(operation='injected_monitor_loss',error='OSError: authored observation loss',policy='fail lease and terminate observed descendants'))\n  raise OSError('authored observation loss')\n return original(root,observe)\ns.disk_bytes=broken\ns.main()\n"
    )
    name = "monitor-loss-target"
    completed = subprocess.run(
        [
            sys.executable,
            str(wrapper),
            "--name",
            name,
            "--timeout",
            "30",
            "--",
            sys.executable,
            str(child),
            str(pidfile),
        ],
        env=__import__("os").environ.copy() | {"PYTHONPATH": str(Path.cwd())},
        capture_output=True,
        text=True,
        timeout=45,
    )
    job = json.loads((ROOT / "jobs" / (name + ".json")).read_text())
    cleanup = json.loads((ROOT / "jobs" / (name + ".cleanup.receipt")).read_text())
    pid = int(pidfile.read_text())
    proc = Path(f"/proc/{pid}/stat")
    state = proc.read_text().rsplit(")", 1)[1].split()[0] if proc.exists() else None
    lease = json.loads((ROOT / "jobs" / (name + ".lease.json")).read_text())
    assert job["status"] == "FAILED" and "authored observation loss" in job["failure"]
    assert not lease["healthy"] and state in {None, "Z"} and not cleanup["remaining"]
    save(
        output / "results.json",
        dict(
            status="PASS",
            target_job=job,
            cleanup=cleanup,
            escaped_child_pid=pid,
            escaped_child_state=state,
            lease_healthy=lease["healthy"],
            wrapper_exit=completed.returncode,
            wrapper_stderr=completed.stderr,
            scope="Injected monitoring loss after two real samples; observed child escapes process group and must be terminated by PID/start-time guarded cleanup",
        ),
    )


def numerical(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock = json.loads((PUBLIC / "cycle-15-selection.json").read_text())
    fits = json.loads((ROOT / "role-fits/fits.json").read_text())["fits"]
    meta = json.loads((ROOT / "matched-features/labels.json").read_text())
    names = {
        max(
            (n for n in fits if n.startswith(width)),
            key=lambda n: (
                lock["summary"][n + "/independent"]["metrics"]["grouping"]["macro_f1"],
                lock["summary"][n + "/independent"]["metrics"]["role"]["macro_f1"],
            ),
        )
        for width in ["compressed", "full"]
    }
    if lock["selected"].split("/")[0] in fits:
        names.add(lock["selected"].split("/")[0])
    refits = []
    for name in sorted(names):
        fitted = RoleReadout.load(fits[name]["path"])
        x = np.load(ROOT / "matched-features" / (fitted.width + ".npy"), mmap_mode="r")
        refit = RoleReadout.fit(
            x, meta["labels"], meta["groups"], True, fitted.regularization, fitted.seed
        )
        drift = max(
            float(np.max(np.abs(getattr(fitted, k) - getattr(refit, k))))
            for k in ["mean", "scale", "weight", "attach_weight"]
        )
        raw_a = (
            np.c_[np.ones(min(128, len(x))), (x[:128] - fitted.mean) / fitted.scale]
            @ fitted.weight
        )
        raw_b = (
            np.c_[np.ones(min(128, len(x))), (x[:128] - refit.mean) / refit.scale]
            @ refit.weight
        )
        raw = float(np.max(np.abs(raw_a - raw_b)))
        assert max(drift, raw) <= 1e-10
        refits.append(
            dict(
                model=name,
                parameter_drift=drift,
                raw_score_drift=raw,
                dimensions=len(fitted.mean),
                contract_equal=fitted.contract == refit.contract,
            )
        )
    data = json.loads((PUBLIC / "cycle-15-data-lock.json").read_text())
    checked = {}
    for path, expected in data["reused_artifacts"].items():
        p = Path(path)
        mode = p.stat().st_mode & 0o777
        if mode == 0:
            p.chmod(0o600)
        try:
            actual = sha(p)
        finally:
            if mode == 0:
                p.chmod(0)
        assert actual == expected
        checked[path] = actual
    source = json.loads((OLD / "role-data-lock.json").read_text())["source_sha256"]
    for name, expected in source.items():
        p = Path(".semantic/cycle-11/sources/up-english") / name
        assert sha(p) == expected
        checked[str(p)] = expected
    assert all(sha(p) == value for p, value in lock["source_hashes"].items())
    save(
        output / "results.json",
        dict(
            status="PASS",
            refits=refits,
            source_corpus_hashes=checked,
            execution_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            scope="Fresh source checkout; reused pinned environment, assets and identical cached training rows. No independent installation.",
        ),
    )


def neural(output):
    from . import cycle14_verify as old

    old.ROOT = ROOT
    old.neural(output)


def parity(output):
    from . import cycle14_runtime as old

    old.configuration = configuration
    selected = json.loads((PUBLIC / "cycle-15-selection.json").read_text())[
        "selected_profile"
    ]
    old.pilot(output, selected)


def faults(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock = json.loads((PUBLIC / "cycle-15-selection.json").read_text())
    cfg = configuration(output, lock["selected_profile"])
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["numerical", "neural", "parity", "faults", "monitor"],
        required=True,
    )
    p.add_argument("--output", required=True)
    a = p.parse_args()
    globals()[a.mode](a.output)
