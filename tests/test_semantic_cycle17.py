"""Runtime snapshot/guard and fresh dynamic invocation risks introduced in Cycle 17."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from perception.atomspace import AtomSpace, variable as V
from perception.operation_reads import ReadView, operation_reads
from experiments.semantic.cycle14_runtime import RUNTIME


def test_operation_snapshot_stale_guard_and_uncertain_write_clear(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ITER_RUNTIME_V17", "1")
    with AtomSpace(tmp_path / "native", RUNTIME) as owner:
        old = ["Proposal", "v1", "EVIDENCE_VERSION", "m", "origin", "ACTIVE_INPUT"]
        new = ["Proposal", "v2", "EVIDENCE_VERSION", "m", "correction", "ACTIVE_INPUT"]
        owner.apply("initial", [old, ["Active", "v1"]])
        pipeline = SimpleNamespace(space=owner)
        message = SimpleNamespace(message_id="m", conversation_id="c")
        pattern = [
            ",",
            ["Proposal", V("v"), "EVIDENCE_VERSION", "m", V("p"), "ACTIVE_INPUT"],
            ["Active", V("v")],
        ]
        with operation_reads(pipeline, message, None):
            assert pipeline.space.query(pattern, V("v"), 100000) == ["v1"]
            owner.apply("correction", [new, ["Active", "v2"]], [["Active", "v1"]])
            with pytest.raises(RuntimeError, match="stale_required_atom"):
                pipeline.space.apply(
                    "stale", [["Active", "bad"]], require=[["Active", "v1"]]
                )
            assert pipeline.space.query(pattern, V("v"), 100000) == ["v2"]
        assert pipeline.space is owner
        query = dict(pattern=["Active", V("v")], template=V("v"), limit=100)
        view = ReadView(owner, [query], owner.read_batch([query]))
        original = owner.apply

        def lost(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("lost acknowledgement")

        monkeypatch.setattr(owner, "apply", lost)
        with pytest.raises(RuntimeError, match="lost acknowledgement"):
            view.apply("uncertain", [["Active", "v3"]])
        assert "v3" in view.query(**query)
        assert not owner.query(["Active", "bad"])
        with pytest.raises(ValueError, match="READ_BATCH_CAPACITY"):
            owner.read_batch([query] * 17)
        with pytest.raises(ValueError, match="READ_BATCH_CONTRACT"):
            owner.read_batch([dict(query, add=[["Active", "bad"]])])
    with AtomSpace(tmp_path / "native", RUNTIME) as reopened:
        assert reopened.query(["Active", "v3"]) == [["Active", "v3"]]
        assert reopened.query(["Active", "v1"]) == []


def test_dynamic_source_reload_same_timestamp_errors_and_recreation(tmp_path):
    helper = tmp_path / "tool.py"
    payload = tmp_path / "payload.json"
    result = tmp_path / "result.json"
    payload.write_text('{"args":[],"kwargs":{}}')
    env = dict(os.environ, ITER_RUNTIME_V17="1")

    def invoke(action="__tool_metadata__"):
        result.unlink(missing_ok=True)
        p = subprocess.run(
            [
                sys.executable,
                str(Path("utils.py").resolve()),
                "--invoke",
                str(helper),
                action,
                str(result),
                str(payload),
            ],
            env=env,
            capture_output=True,
            timeout=5,
        )
        assert p.returncode == 0, p.stderr
        return json.loads(result.read_text())

    helper.write_text('DESCRIPTION="one"\ndef run(first=1):return first\n')
    stamp = helper.stat().st_mtime_ns
    assert invoke()["result"] == {"description": "one", "parameters": ["first"]}
    helper.write_text('DESCRIPTION="two"\ndef run(other=2):return other\n')
    os.utime(helper, ns=(stamp, stamp))
    assert invoke()["result"] == {"description": "two", "parameters": ["other"]}
    helper.rename(tmp_path / "renamed.py")
    assert not invoke()["ok"]
    helper.write_text(
        'DESCRIPTION="new"\ndef run():raise ValueError("expected failure")\n'
    )
    assert invoke()["result"]["description"] == "new"
    assert "expected failure" in invoke("run")["error"]
    payload.write_text("not json")
    assert not invoke()["ok"]


def test_actual_metta_hung_helper_group_cleanup_and_request_isolation(tmp_path):
    import time

    repo = Path(__file__).resolve().parents[1]
    dependency = repo / ".semantic/cycle-9/agent-runtime/repos/petta_lib_easypy"
    (tmp_path / "repos").mkdir()
    (tmp_path / "repos/petta_lib_easypy").symlink_to(
        dependency, target_is_directory=True
    )
    for name in ["utils.py", "utils.metta", "tui.py"]:
        (tmp_path / name).symlink_to(repo / name)
    helper = tmp_path / "hang.py"
    helper.write_text(
        'import os,subprocess,time\nfrom pathlib import Path\ndef run():\n p=subprocess.Popen(["/usr/bin/python3","-c","import time;time.sleep(30)"])\n Path("child.pid").write_text(str(p.pid))\n time.sleep(30)\n return "LATE_RESULT"\n'
    )
    (tmp_path / "good.py").write_text('def run():return "NEXT_REQUEST_OK"\n')
    entry = tmp_path / "check.metta"
    entry.write_text(
        '!(import! &self utils)\n!(println! (invoke_dynamic "hang.py" "run" () (no-kwargs) 1))\n!(println! (invoke_dynamic "good.py" "run" () (no-kwargs) 3))\n'
    )
    env = dict(
        os.environ,
        ITER_RUNTIME_V17="1",
        ITER_TUI="0",
        PATH="/usr/bin:/bin:" + os.environ["PATH"],
        ITER_DYNAMIC_LIFETIME_TRACE=str(tmp_path / "lifetime.jsonl"),
    )
    result = subprocess.run(
        [
            "swipl",
            "-q",
            "-s",
            str(repo / "experiments/semantic/cycle10_main.pl"),
            "--",
            str(RUNTIME),
            str(entry),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (
        "TIMEOUT" in result.stdout
        and "NEXT_REQUEST_OK" in result.stdout
        and "LATE_RESULT" not in result.stdout
    )
    pid = int((tmp_path / "child.pid").read_text())
    stat = Path(f"/proc/{pid}/stat")
    deadline = time.monotonic() + 2
    while (
        stat.exists()
        and stat.read_text().split()[2] != "Z"
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)
    assert not stat.exists() or stat.read_text().split()[2] == "Z"
    lifetimes = [
        json.loads(s) for s in (tmp_path / "lifetime.jsonl").read_text().splitlines()
    ]
    assert len(lifetimes) == 2
    assert lifetimes[0]["seconds"] >= 1


def test_reference_bound_at_native_policy_boundary(tmp_path):
    """Synthetic parser rows isolate the bound; this is not extraction success."""
    from perception.contextual_binding import reference
    from perception.contracts import Message
    from experiments.semantic.cycle17_fixtures import development

    case = next(c for c in development() if c["name"] == "dev-original-withdrawal")
    opening, original = case["messages"][:2]
    names = [
        "Mira",
        "Lena",
        "Alice",
        "Nia",
        "Sara",
        "Emma",
        "Olivia",
        "Sophia",
        "Ava",
        "Mia",
        "Isabella",
        "Amelia",
        "Evelyn",
        "Abigail",
        "Emily",
        "Ella",
        "Zoe",
    ]
    tokens = [
        SimpleNamespace(
            idx=opening["text"].index(n),
            text=n,
            pos_="PROPN",
            dep_="nsubj",
            ent_type_="PERSON",
        )
        for n in names
    ]
    rows = [
        dict(
            id="candidate-" + str(i), head=i, components=[[t.idx, t.idx + len(t.text)]]
        )
        for i, t in enumerate(tokens)
    ]
    pronoun = SimpleNamespace(
        idx=0,
        text="She",
        lower_="she",
        sent=SimpleNamespace(text=original["text"]),
        pos_="PRON",
    )
    observed = dict(id="pronoun", head=0, components=[[0, 3]])
    msg = Message(
        original["id"],
        "fixture",
        "alice",
        original["timestamp"],
        original["text"],
        case["context"],
    )
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        atoms = [
            ["Message", r["id"], case["context"], "alice", r["timestamp"], r["text"], i]
            for i, r in enumerate([opening, original])
        ]
        atoms += [
            ["Occurrence", r["id"], opening["id"], r["components"], t.text, "PROPN"]
            for r, t in zip(rows, tokens)
        ]
        atoms += [
            ["Occurrence", "pronoun", original["id"], [[0, 3]], "She", "PRON"],
            ["Support", "e", "a", opening["id"], "group", "OBSERVATION"],
            ["Active", "e"],
        ]
        space.apply("native-policy-fixture", atoms)
        pipeline = SimpleNamespace(
            space=space,
            contracts17=True,
            profile={"id": "synthetic-native-policy-only"},
            _scope=lambda *a: (
                "speaker",
                "POSITIVE",
                "ASSERTED",
                "CURRENT",
                "DIRECT",
                "UNQUOTED",
            ),
            rows=lambda mid: rows if mid == opening["id"] else [observed],
            version=lambda mid: "version-" + mid,
            extractor=SimpleNamespace(parse=lambda m: tokens),
        )
        participant, proposals, _ = reference(
            pipeline, msg, [pronoun], pronoun, observed, "original"
        )
        detail = json.loads(next(a[4] for a in proposals if a[0] == "Proposal"))
        assert participant == "original" and detail["antecedent"] is None
        assert detail["eligible"] == [r["id"] for r in rows[-16:]]
        assert detail["candidate_bound"] == 16 and not detail["admission_complete"]
